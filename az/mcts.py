"""PUCT Monte-Carlo tree search for a single-agent, deterministic, sparse-reward game.

AlphaZero-style search used for one-player planning (a build order): there is no opponent and
no sign flip.  Values are *returns* (sum of future rewards, discounted by ``gamma``).  The game
is deterministic, so every edge caches its child state and reward; there is no transposition
table (tree only).  This module never imports torch: the network lives behind ``Evaluator``.

Design notes
------------
* Q normalisation: returns are unbounded, so Q is min-max normalised with the running min/max
  of every edge mean-return seen in the tree (MuZero style).  With min == max Q normalises to 0.
* Unvisited children: ``q_init="parent"`` gives them the parent's mean value (its network
  value blended with its backed-up returns), clipped to the normalised range; ``"zero"`` gives
  them a raw return of 0.
* Virtual loss: during selection every edge on a pending path gets a virtual visit worth
  ``-virtual_loss`` in normalised-Q units (and counts in the visit denominators).  It is removed
  when the real value is backed up, so only real visits remain afterwards.
* Batching: up to ``batch_size`` leaves are gathered per evaluator call.  A leaf already pending
  in the current batch is never added twice: when a selection runs into one (a *collision*,
  typical in forced lines where virtual loss cannot divert the path) the virtual loss of that
  path is undone and the batch is flushed early.  The collided simulation is simply retried in
  the next batch, so the total number of simulations is exactly ``n_sims``.  Terminal children
  are backed up immediately and are never sent to the evaluator; they count as simulations.
* The root is expanded with one extra evaluator call first.  It counts in ``n_evals`` but is
  not a simulation, so ``sum(visits) == n_sims``.
* Determinism: all randomness comes from the supplied ``rng`` (only root Dirichlet noise and
  temperature sampling); ties break on the lowest action index (``np.argmax``).
* Dead ends: a non-terminal state with no legal action (not the root) is treated as terminal
  with value 0 and is never evaluated.  A root without a legal action raises ``ValueError``.
* No subtree reuse between moves: ``play_episode`` runs a fresh search per move.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

Guide = Callable[[Any], "int | None"]


class Game(Protocol):
    """A deterministic single-agent game with opaque states."""

    n_actions: int

    def legal_mask(self, state: Any) -> np.ndarray:
        """bool[n_actions]; at least one True unless the state is terminal."""
        ...

    def step(self, state: Any, action: int) -> tuple[Any, float, bool]:
        """(next_state, reward, done).  Pure: never mutates ``state``."""
        ...

    def features(self, state: Any) -> np.ndarray:
        """float32[F] network input for ``state``."""
        ...


class Evaluator(Protocol):
    """Batched policy/value network: feats float32[B,F], masks bool[B,A] -> (logits, values)."""

    def __call__(self, feats: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (policy_logits float32[B,A] (unmasked is fine), values float32[B])."""
        ...


@dataclass(frozen=True)
class MCTSConfig:
    n_sims: int = 64
    batch_size: int = 8
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_frac: float = 0.25
    virtual_loss: float = 1.0
    gamma: float = 1.0
    guide_bonus: float = 0.0
    q_init: str = "parent"
    temp_high: float = 1.0
    temp_low: float = 0.0
    temp_moves: int = 15

    def __post_init__(self) -> None:
        if self.n_sims < 1:
            raise ValueError(f"n_sims must be >= 1, got {self.n_sims}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.q_init not in ("parent", "zero"):
            raise ValueError(f"q_init must be 'parent' or 'zero', got {self.q_init!r}")
        if not 0.0 <= self.guide_bonus <= 1.0:
            raise ValueError(f"guide_bonus must be in [0, 1], got {self.guide_bonus}")
        if not 0.0 <= self.dirichlet_frac <= 1.0:
            raise ValueError(f"dirichlet_frac must be in [0, 1], got {self.dirichlet_frac}")


@dataclass
class SearchResult:
    visits: np.ndarray  # int64[A] root visit counts
    q: np.ndarray  # float64[A] mean return per root action, nan if unvisited
    value: float  # root mean return
    prior: np.ndarray  # float64[A] root prior after guide and noise
    n_nodes: int  # tree nodes created (root included)
    n_evals: int  # evaluator calls (root expansion included)
    max_depth: int  # deepest edge count from the root


@dataclass
class Move:
    features: np.ndarray
    mask: np.ndarray
    pi: np.ndarray
    reward: float
    action: int
    root_value: float


@dataclass
class Episode:
    moves: list[Move]
    total_return: float  # undiscounted sum of rewards
    final_state: Any
    done: bool  # False if max_moves was hit first


class _Node:
    __slots__ = (
        "children",
        "expanded",
        "legal",
        "n",
        "n_sum",
        "pending",
        "prior",
        "reward",
        "state",
        "terminal",
        "v0",
        "vl",
        "vl_sum",
        "w",
        "w_sum",
    )

    def __init__(self, state: Any, legal: np.ndarray, terminal: bool) -> None:
        self.state = state
        self.legal = legal
        self.terminal = terminal
        self.expanded = False
        self.pending = False
        self.v0 = 0.0
        self.n_sum = 0
        self.vl_sum = 0
        self.w_sum = 0.0

    def expand(self, prior: np.ndarray, value: float) -> None:
        a = len(prior)
        self.prior = prior
        self.v0 = value
        self.n = np.zeros(a, dtype=np.int64)
        self.vl = np.zeros(a, dtype=np.int64)
        self.w = np.zeros(a)
        self.reward = np.zeros(a)
        self.children: list[_Node | None] = [None] * a
        self.expanded = True
        self.pending = False

    def value(self) -> float:
        """Mean return from this state: network value blended with backed-up returns."""
        return (self.v0 + self.w_sum) / (1 + self.n_sum)


def _masked_softmax(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Softmax over legal actions only; non-finite legal logits count as the minimum."""
    z = np.asarray(logits, dtype=np.float64)[legal]
    finite = np.isfinite(z)
    z = np.where(finite, z, z[finite].min() if finite.any() else 0.0)
    e = np.exp(z - z.max())
    prior = np.zeros(len(legal))
    prior[legal] = e / e.sum()
    return prior


class _Search:
    def __init__(
        self,
        game: Game,
        evaluator: Evaluator,
        cfg: MCTSConfig,
        guide: Guide | None,
    ) -> None:
        self.game = game
        self.evaluator = evaluator
        self.cfg = cfg
        self.guide = guide if cfg.guide_bonus > 0.0 else None
        self.lo = math.inf
        self.hi = -math.inf
        self.n_nodes = 0
        self.n_evals = 0
        self.max_depth = 0

    # -- node construction / expansion ---------------------------------------------------
    def _make_node(self, state: Any, done: bool) -> _Node:
        self.n_nodes += 1
        legal = np.asarray(self.game.legal_mask(state), dtype=bool)
        return _Node(state, legal, terminal=done or not legal.any())

    def _evaluate(self, nodes: list[_Node]) -> tuple[np.ndarray, np.ndarray]:
        feats = np.stack([self.game.features(nd.state) for nd in nodes]).astype(np.float32)
        masks = np.stack([nd.legal for nd in nodes])
        logits, values = self.evaluator(feats, masks)
        self.n_evals += 1
        return np.asarray(logits), np.asarray(values, dtype=np.float64)

    def _expand(self, node: _Node, logits: np.ndarray, value: float) -> None:
        prior = _masked_softmax(logits, node.legal)
        if self.guide is not None:
            g = self.guide(node.state)
            if g is not None and 0 <= g < len(prior) and node.legal[g]:
                b = self.cfg.guide_bonus
                prior = (1.0 - b) * prior
                prior[g] += b
        node.expand(prior, float(value))

    # -- selection -----------------------------------------------------------------------
    def _pick(self, node: _Node) -> int:
        cfg = self.cfg
        n, vl = node.n, node.vl
        base = node.value() if cfg.q_init == "parent" else 0.0
        visited = n > 0
        q = np.where(visited, node.w / np.maximum(n, 1), base)
        span = self.hi - self.lo
        qn = (q - self.lo) / span if span > 0.0 else np.zeros_like(q)
        qn = np.where(visited, qn, np.clip(qn, 0.0, 1.0))
        if node.vl_sum:
            qn = np.where(vl > 0, (qn * n - cfg.virtual_loss * vl) / np.maximum(n + vl, 1), qn)
        total = max(node.n_sum + node.vl_sum, 1)
        score = qn + cfg.c_puct * node.prior * math.sqrt(total) / (1.0 + n + vl)
        return int(np.argmax(np.where(node.legal, score, -np.inf)))

    def _select(self, root: _Node) -> tuple[list[tuple[_Node, int]], _Node] | None:
        """Walk to a leaf, applying virtual loss.  None on a collision with a pending leaf."""
        path: list[tuple[_Node, int]] = []
        node = root
        while True:
            a = self._pick(node)
            child = node.children[a]
            if child is None:
                state, reward, done = self.game.step(node.state, a)
                child = self._make_node(state, bool(done))
                node.children[a] = child
                node.reward[a] = float(reward)
            if child.pending:
                self._undo(path)
                return None
            node.vl[a] += 1
            node.vl_sum += 1
            path.append((node, a))
            if child.terminal or not child.expanded:
                self.max_depth = max(self.max_depth, len(path))
                return path, child
            node = child

    def _undo(self, path: list[tuple[_Node, int]]) -> None:
        for node, a in path:
            node.vl[a] -= 1
            node.vl_sum -= 1

    # -- backup --------------------------------------------------------------------------
    def _backup(self, path: list[tuple[_Node, int]], leaf_value: float) -> None:
        g = leaf_value
        gamma = self.cfg.gamma
        for node, a in reversed(path):
            g = float(node.reward[a]) + gamma * g
            node.n[a] += 1
            node.w[a] += g
            node.vl[a] -= 1
            node.n_sum += 1
            node.vl_sum -= 1
            node.w_sum += g
            q = node.w[a] / node.n[a]
            self.lo = min(self.lo, q)
            self.hi = max(self.hi, q)

    # -- driver --------------------------------------------------------------------------
    def run(self, root_state: Any, rng: np.random.Generator, add_noise: bool) -> SearchResult:
        cfg = self.cfg
        root = self._make_node(root_state, False)
        if root.terminal:
            raise ValueError("search root is terminal or has no legal action")
        logits, values = self._evaluate([root])
        self._expand(root, logits[0], float(values[0]))
        if add_noise and cfg.dirichlet_frac > 0.0:
            legal = root.legal
            noise = rng.dirichlet(np.full(int(legal.sum()), cfg.dirichlet_alpha))
            root.prior[legal] = (1.0 - cfg.dirichlet_frac) * root.prior[legal]
            root.prior[legal] += cfg.dirichlet_frac * noise

        done = 0
        while done < cfg.n_sims:
            batch: list[tuple[list[tuple[_Node, int]], _Node]] = []
            while len(batch) < cfg.batch_size and done + len(batch) < cfg.n_sims:
                picked = self._select(root)
                if picked is None:
                    break
                path, leaf = picked
                if leaf.terminal:
                    self._backup(path, 0.0)
                    done += 1
                else:
                    leaf.pending = True
                    batch.append(picked)
            if batch:
                nodes = [leaf for _, leaf in batch]
                logits, values = self._evaluate(nodes)
                for i, (path, leaf) in enumerate(batch):
                    self._expand(leaf, logits[i], float(values[i]))
                    self._backup(path, float(values[i]))
                done += len(batch)

        visits = root.n.copy()
        q = np.full(len(visits), np.nan)
        seen = visits > 0
        q[seen] = root.w[seen] / visits[seen]
        return SearchResult(
            visits=visits,
            q=q,
            value=root.value(),
            prior=root.prior.copy(),
            n_nodes=self.n_nodes,
            n_evals=self.n_evals,
            max_depth=self.max_depth,
        )


def search(
    game: Game,
    state: Any,
    evaluator: Evaluator,
    cfg: MCTSConfig,
    rng: np.random.Generator,
    guide: Guide | None = None,
    add_noise: bool = True,
) -> SearchResult:
    """Run ``cfg.n_sims`` PUCT simulations from ``state`` and return the root statistics."""
    return _Search(game, evaluator, cfg, guide).run(state, rng, add_noise)


def select_action(visits: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Argmax (lowest index on ties) at T <= 1e-6, else sample proportional to visits**(1/T)."""
    visits = np.asarray(visits, dtype=np.float64)
    seen = visits > 0
    if not seen.any():
        raise ValueError("cannot select an action: no action has any visits")
    if temperature <= 1e-6:
        return int(np.argmax(visits))
    z = np.full(len(visits), -np.inf)
    z[seen] = np.log(visits[seen]) / temperature
    p = np.exp(z - z.max())
    return int(rng.choice(len(visits), p=p / p.sum()))


def temperature(move_index: int, cfg: MCTSConfig) -> float:
    """``temp_high`` for the first ``temp_moves`` moves, ``temp_low`` afterwards."""
    return cfg.temp_high if move_index < cfg.temp_moves else cfg.temp_low


def returns_to_go(rewards: list[float] | np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """G_t = r_t + gamma * G_{t+1}: the value targets for one episode."""
    out = np.zeros(len(rewards))
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = float(rewards[t]) + gamma * g
        out[t] = g
    return out


def uniform_evaluator(n_actions: int) -> Evaluator:
    """Uninformative evaluator: zero logits, zero value (for tests and baselines)."""

    def evaluate(feats: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = len(feats)
        return np.zeros((b, n_actions), dtype=np.float32), np.zeros(b, dtype=np.float32)

    return evaluate


def play_episode(
    game: Game,
    state: Any,
    evaluator: Evaluator,
    cfg: MCTSConfig,
    rng: np.random.Generator,
    guide: Guide | None = None,
    max_moves: int = 1000,
    add_noise: bool = True,
) -> Episode:
    """Self-play: search at every move, sample with the temperature schedule, step the game."""
    moves: list[Move] = []
    total = 0.0
    done = False
    for i in range(max_moves):
        res = search(game, state, evaluator, cfg, rng, guide, add_noise)
        action = select_action(res.visits, temperature(i, cfg), rng)
        feats = np.asarray(game.features(state), dtype=np.float32)
        mask = np.asarray(game.legal_mask(state), dtype=bool)
        state, reward, done = game.step(state, action)
        pi = res.visits / res.visits.sum()
        moves.append(Move(feats, mask, pi, float(reward), action, res.value))
        total += float(reward)
        if done:
            break
    return Episode(moves=moves, total_return=total, final_state=state, done=bool(done))
