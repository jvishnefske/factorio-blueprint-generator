import copy
import json
import math
import random

# Import Pydantic models from the new models.py file
from models import (
    BlueprintState,
    EntityInstance,
    EntityType,
    EntityTypeID,
    ItemID,
    Position,
    Recipe,
    RecipeID,
)

# Import the factorio-draftsman library for the final export step
try:
    from draftsman.blueprintable import Blueprint
    from draftsman.entity import Entity

    DRAFTSMAN_INSTALLED = True
    DRAFTSMAN_MISSING = ""
except ImportError as e:
    # Reported when an export is asked for, not on import (importing main must stay silent).
    DRAFTSMAN_INSTALLED = False
    DRAFTSMAN_MISSING = str(e)


# ==============================================================================
# PART 1: PYDANTIC MODELS (The Core Data Interface)
# ==============================================================================
# Models are now in models.py


# ==============================================================================
# PART 2: SOFTWARE MODULES
# ==============================================================================


# --- MODULE 1: Game Data Loader ---
class GameDataLoader:
    @staticmethod
    def load_from_json(
        entity_json_path: str, recipe_json_path: str
    ) -> tuple[dict[EntityTypeID, EntityType], dict[RecipeID, Recipe]]:
        with open(entity_json_path) as f:
            entity_data = json.load(f)
        with open(recipe_json_path) as f:
            recipe_data = json.load(f)

        # Ensure the 'type_id' value within each entity's dictionary is also an EntityTypeID
        entity_types = {
            EntityTypeID(k): EntityType(**{**v, "type_id": EntityTypeID(v["type_id"])})
            for k, v in entity_data.items()
        }
        # For recipes, we need to handle nested RecipeIngredient items
        recipes = {}
        for recipe_id_str, recipe_dict in recipe_data.items():
            ingredients = [
                {"item_id": ItemID(ing["item_id"]), "amount": ing["amount"]}
                for ing in recipe_dict["ingredients"]
            ]
            products = [
                {"item_id": ItemID(prod["item_id"]), "amount": prod["amount"]}
                for prod in recipe_dict["products"]
            ]
            recipes[RecipeID(recipe_id_str)] = Recipe(
                recipe_id=RecipeID(recipe_id_str),
                ingredients=ingredients,
                products=products,
                energy_required_seconds=recipe_dict["energy_required_seconds"],
                category=recipe_dict.get(
                    "category", "crafting"
                ),  # Assuming 'crafting' as default if not specified
            )
        return entity_types, recipes


# --- MODULE 2: Production Calculator ---
class ProductionCalculator:
    def __init__(
        self, entity_types: dict[EntityTypeID, EntityType], recipes: dict[RecipeID, Recipe]
    ):
        self.entity_types = entity_types
        self.recipes = recipes

    def calculate_requirements(self, target_production: dict[ItemID, float]) -> BlueprintState:
        """A simplified calculator. A real one would be recursive."""
        entities_to_create = []
        entity_counter = 1

        for item_id, rate in target_production.items():
            # Find a recipe that produces this item
            producing_recipe_id = next(
                (
                    rid
                    for rid, r in self.recipes.items()
                    if any(p.item_id == item_id for p in r.products)
                ),
                None,
            )
            if not producing_recipe_id:
                continue

            recipe = self.recipes[producing_recipe_id]
            # Assume we are using assembling-machine-2
            assembler_type = self.entity_types["assembling-machine-2"]

            # Calculate how many machines are needed
            items_per_second_per_machine = (
                len(recipe.products)
                / recipe.energy_required_seconds
                * assembler_type.crafting_speed
            )
            machines_needed = math.ceil(rate / items_per_second_per_machine)

            print(
                f"To produce {rate}/s of {item_id}, we need {machines_needed} assemblers "
                f"with recipe '{producing_recipe_id}'"
            )

            for _ in range(machines_needed):
                entities_to_create.append(
                    EntityInstance(
                        entity_number=entity_counter,
                        entity_type_id=assembler_type.type_id,
                        recipe_id=producing_recipe_id,
                    )
                )
                entity_counter += 1

        # Add a substation to power everything
        entities_to_create.append(
            EntityInstance(entity_number=entity_counter, entity_type_id=EntityTypeID("substation"))
        )

        return BlueprintState(entities=entities_to_create)


# --- MODULE 3: State Manager & Constraint Validator ---
class StateManager:
    def __init__(self, entity_definitions: dict[EntityTypeID, EntityType]):
        self.entity_definitions = entity_definitions

    def get_entity_bounds(self, entity: EntityInstance) -> tuple[float, float, float, float]:
        """Calculates the bounding box of a single entity."""
        if not entity.position:
            raise ValueError("Entity has no position.")
        size = self.entity_definitions[entity.entity_type_id].size
        # Center of entity is at (pos.x, pos.y), calculate corners
        half_width = size.width / 2.0
        half_height = size.height / 2.0
        x_min = entity.position.x - half_width
        x_max = entity.position.x + half_width
        y_min = entity.position.y - half_height
        y_max = entity.position.y + half_height
        return x_min, x_max, y_min, y_max

    def do_entities_overlap(self, entity1: EntityInstance, entity2: EntityInstance) -> bool:
        """Checks if two entities' bounding boxes overlap."""
        e1_x_min, e1_x_max, e1_y_min, e1_y_max = self.get_entity_bounds(entity1)
        e2_x_min, e2_x_max, e2_y_min, e2_y_max = self.get_entity_bounds(entity2)

        # Check for non-overlap
        if e1_x_max <= e2_x_min or e1_x_min >= e2_x_max:
            return False
        # They overlap unless separated on the y axis too
        return not (e1_y_max <= e2_y_min or e1_y_min >= e2_y_max)

    def is_state_valid(self, state: BlueprintState) -> bool:
        """Checks the entire state for validity (currently just for overlaps)."""
        for i in range(len(state.entities)):
            for j in range(i + 1, len(state.entities)):
                if self.do_entities_overlap(state.entities[i], state.entities[j]):
                    return False  # Found an overlap
        return True


# --- MODULE 4: Fitness Evaluator ---
class FitnessEvaluator:
    def __init__(self, state_manager: StateManager, target_production: dict[ItemID, float]):
        self.state_manager = state_manager
        self.target_production = target_production

    def evaluate_footprint(self, state: BlueprintState) -> float:
        """Calculates the total area of the layout's bounding box."""
        if not state.entities:
            return 0.0

        min_x, max_x, min_y, max_y = float("inf"), float("-inf"), float("inf"), float("-inf")

        for entity in state.entities:
            e_min_x, e_max_x, e_min_y, e_max_y = self.state_manager.get_entity_bounds(entity)
            min_x = min(min_x, e_min_x)
            max_x = max(max_x, e_max_x)
            min_y = min(min_y, e_min_y)
            max_y = max(max_y, e_max_y)

        return (max_x - min_x) * (max_y - min_y)

    def evaluate_total_production_cost(self) -> float:
        """Calculates a cost based on the total target production rate."""
        return sum(self.target_production.values()) * 1000.0

    def evaluate(self, state: BlueprintState) -> float:
        """Calculates the total fitness score (lower is better)."""
        # Primary objective: minimize footprint. More objectives could be added here.
        footprint_cost = self.evaluate_footprint(state)
        total_production_cost = self.evaluate_total_production_cost()

        # Combine objectives. Lower score is better.
        return footprint_cost + total_production_cost


# --- MODULE 5: Optimization Engine ---
class SimulatedAnnealingOptimizer:
    def __init__(
        self,
        state_manager: StateManager,
        fitness_evaluator: FitnessEvaluator,
        initial_temp: float,
        final_temp: float,
        alpha: float,
        iterations_per_temp: int,
    ):
        self.state_manager = state_manager
        self.fitness_evaluator = fitness_evaluator
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.alpha = alpha
        self.iterations_per_temp = iterations_per_temp

    def _get_random_neighbor(self, state: BlueprintState) -> BlueprintState:
        """Generates a new state by making a small random change to the current one."""
        neighbor_state = copy.deepcopy(state)

        if not neighbor_state.entities:
            return neighbor_state

        # Choose a random entity to move
        entity_to_move = random.choice(neighbor_state.entities)

        # Move it by a small random amount
        move_x = random.uniform(-2, 2)
        move_y = random.uniform(-2, 2)
        entity_to_move.position.x += move_x
        entity_to_move.position.y += move_y

        # Round to snap to grid (Factorio entities have 0.5 grid alignment)
        entity_to_move.position.x = round(entity_to_move.position.x * 2) / 2
        entity_to_move.position.y = round(entity_to_move.position.y * 2) / 2

        return neighbor_state

    def optimize(self, initial_state: BlueprintState) -> BlueprintState:
        """Performs the simulated annealing optimization."""
        # Ensure all entities have an initial random position before starting optimization
        max_attempts = 100  # Prevent infinite loop for impossible initial placements
        for _ in range(max_attempts):
            temp_state = copy.deepcopy(initial_state)  # Start fresh for each attempt
            grid_size = len(temp_state.entities) * 5  # Or a fixed grid size

            for entity in temp_state.entities:
                # Assign a random position to each entity
                entity.position = Position(
                    x=round(random.uniform(-grid_size, grid_size) * 2) / 2,
                    y=round(random.uniform(-grid_size, grid_size) * 2) / 2,
                )

            if self.state_manager.is_state_valid(temp_state):
                current_state = temp_state
                break
        else:  # If loop completes without finding a valid initial state
            raise RuntimeError(
                "Could not find a valid initial placement for entities within given attempts."
            )

        current_score = self.fitness_evaluator.evaluate(current_state)
        best_state = copy.deepcopy(current_state)
        best_score = current_score

        temp = self.initial_temp

        while temp > self.final_temp:
            for _ in range(self.iterations_per_temp):
                neighbor_state = self._get_random_neighbor(current_state)

                # If the new state is invalid, discard it
                if not self.state_manager.is_state_valid(neighbor_state):
                    continue

                neighbor_score = self.fitness_evaluator.evaluate(neighbor_state)

                delta = neighbor_score - current_score

                # If the new state is better, or if we accept a worse state by chance
                if delta < 0 or random.uniform(0, 1) < math.exp(-delta / temp):
                    current_state = neighbor_state
                    current_score = neighbor_score

                    if current_score < best_score:
                        best_state = copy.deepcopy(current_state)
                        best_score = current_score

            print(
                f"Temp: {temp:.2f}, Current Score: {current_score:.2f}, "
                f"Best Score: {best_score:.2f}"
            )
            temp *= self.alpha

        return best_state


# --- MODULE 6: Blueprint Exporter ---
class BlueprintExporter:
    @staticmethod
    def to_draftsman_string(state: BlueprintState) -> str | None:
        if not DRAFTSMAN_INSTALLED:
            print(f"Cannot export: factorio-draftsman is not installed ({DRAFTSMAN_MISSING}).")
            print("Install it with: pip install factorio-draftsman")
            return None

        blueprint = Blueprint()
        blueprint.label = state.name

        for entity_instance in state.entities:
            if entity_instance.position is None:
                continue

            # Create an Entity instance and append it to the blueprint's entities list
            # Pass position as a dictionary; Draftsman's Vector conversion usually handles it.
            new_entity = Entity(
                name=entity_instance.entity_type_id,
                position={"x": entity_instance.position.x, "y": entity_instance.position.y},
                direction=entity_instance.direction.value,
                similar_entities=None,  # Required by this specific draftsman version
            )
            if entity_instance.recipe_id:
                new_entity.recipe = entity_instance.recipe_id

            # The 'similar_entities' argument is typically handled by the library internally
            # or is None for a new entity. Directly appending the created Entity object
            # is the standard way to add entities to a blueprint in draftsman.
            blueprint.entities.append(new_entity)

        return blueprint.to_string()


# ==============================================================================
# PART 3: MAIN EXECUTION
# ==============================================================================


def main():
    # --- Setup: Create dummy game data files ---
    entity_data = {
        "assembling-machine-2": {
            "type_id": "assembling-machine-2",
            "size": {"width": 3, "height": 3},
            "crafting_speed": 0.75,
        },
        "substation": {
            "type_id": "substation",
            "size": {"width": 2, "height": 2},
            "supply_area": {"width": 18, "height": 18},
        },
        "transport-belt": {
            "type_id": "transport-belt",
            "size": {"width": 1, "height": 1},
            "power_consumption_kw": 0,  # Belts don't consume power directly
        },
    }
    recipe_data = {
        "iron-gear-wheel": {
            "recipe_id": "iron-gear-wheel",
            "ingredients": [{"item_id": "iron-plate", "amount": 2}],
            "products": [{"item_id": "iron-gear-wheel", "amount": 1}],
            "energy_required_seconds": 0.5,
        }
    }
    with open("entities.json", "w") as f:
        json.dump(entity_data, f)
    with open("recipes.json", "w") as f:
        json.dump(recipe_data, f)

    # 1. Load Game Data
    print("--- 1. Loading Game Data ---")
    entity_types, recipes = GameDataLoader.load_from_json("entities.json", "recipes.json")
    print(f"Loaded {len(entity_types)} entity types and {len(recipes)} recipes.")

    # 2. Define Problem and Calculate Requirements
    print("\n--- 2. Defining Problem & Calculating Machine Requirements ---")
    target = {ItemID("iron-gear-wheel"): 5.0}  # Target: 5 iron gears per second

    calculator = ProductionCalculator(entity_types, recipes)
    initial_blueprint_state = calculator.calculate_requirements(target)
    print(
        "Calculation complete. Required entities: "
        f"{[e.entity_type_id for e in initial_blueprint_state.entities]}"
    )

    # 3. Initialize Core Modules
    print("\n--- 3. Initializing Optimization Modules ---")
    state_manager = StateManager(entity_types)
    fitness_evaluator = FitnessEvaluator(state_manager, target)  # Pass target_production here
    optimizer = SimulatedAnnealingOptimizer(
        state_manager=state_manager,
        fitness_evaluator=fitness_evaluator,
        initial_temp=1000,
        final_temp=0.1,
        alpha=0.95,
        iterations_per_temp=50,
    )
    print("Optimizer initialized.")

    # 4. Run Optimization
    print("\n--- 4. Starting Optimization ---")
    optimized_state = optimizer.optimize(initial_blueprint_state)
    print("Optimization finished.")

    # 5. Export Final Blueprint
    print("\n--- 5. Exporting to Blueprint String ---")
    final_blueprint_string = BlueprintExporter.to_draftsman_string(optimized_state)

    if final_blueprint_string:
        print("\nSUCCESS! You can import this string directly into Factorio:\n")
        print("=" * 60)
        print(final_blueprint_string)
        print("=" * 60)


if __name__ == "__main__":
    main()
