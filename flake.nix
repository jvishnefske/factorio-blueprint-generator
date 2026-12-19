{
  description = "factorio-bot: blueprint planner and live speedrun bot (Factorio itself is not included)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs =
    { self, nixpkgs }:
    let
      inherit (nixpkgs) lib;
      # The live bot reads /proc/<pid>/mem and drives X11, so Linux only.
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      fs = lib.fileset;
      # Only what the code needs: no recorded runs, docs or scratch output.
      botFiles = fs.unions [
        ./pyproject.toml
        ./factorio_bot
        (fs.difference ./live ./live/runs)
        ./verify/run.py
        ./verify/e2e.py
        ./verify/scenario
        ./tools
      ];
      srcFor =
        files:
        fs.toSource {
          root = ./.;
          fileset = fs.intersection (fs.gitTracked ./.) files;
        };

      perSystem =
        pkgs:
        let
          python = pkgs.python3;

          # Everything live/ imports. opencv is only for the optional
          # --vision-check ground truth; the run itself reads game memory.
          botPythonPackages = p: [
            p.numpy
            p.scipy
            p.xlib
            p.opencv4
            p.reactivex
          ];
          devPythonPackages = p: [
            p.pytest
            p.pytest-cov
            p.matplotlib
          ];

          # External programs the driver, recorder and viewer shell out to.
          # Factorio is deliberately absent: live/driver.py points at an
          # installed copy by its store path.
          botTools = [
            pkgs.xorg-server # Xvfb
            pkgs.xdotool
            pkgs.imagemagick # import, magick
            pkgs.ffmpeg-full # libx264 + drawtext for the run video
            pkgs.x11vnc
            pkgs.procps # pkill
          ];

          planner = python.pkgs.buildPythonApplication {
            pname = "factorio-bot";
            version = "0.1.0";
            pyproject = true;
            src = srcFor (
              fs.unions [
                ./pyproject.toml
                ./factorio_bot
              ]
            );
            build-system = [ python.pkgs.setuptools ];
            # The `lp` extra: `factorio-bot optimize` needs scipy.
            dependencies = [ python.pkgs.scipy ];
            pythonImportsCheck = [ "factorio_bot" ];
            meta = {
              description = "Parametric Factorio production blueprint generator";
              mainProgram = "factorio-bot";
            };
          };

          botPython = python.withPackages botPythonPackages;

          # live/ is a set of scripts run from a source tree, not an installed
          # package, so the tree is copied whole and the entry points wrapped.
          speedrun = pkgs.stdenvNoCC.mkDerivation {
            pname = "factorio-bot-speedrun";
            version = "0.1.0";
            src = srcFor botFiles;
            nativeBuildInputs = [ pkgs.makeWrapper ];
            dontBuild = true;
            installPhase = ''
              runHook preInstall
              share=$out/share/factorio-bot
              mkdir -p $share $out/bin
              cp -r . $share
              wrap() {
                makeWrapper ${botPython}/bin/python $out/bin/$1 \
                  --add-flags $share/$2 \
                  --prefix PATH : ${lib.makeBinPath botTools} \
                  --unset LD_LIBRARY_PATH
              }
              wrap fbot-speedrun live/speedrun.py
              wrap fbot-lab live/lab.py
              wrap fbot-vncview live/vncview.py
              runHook postInstall
            '';
            meta = {
              description = "Live Factorio speedrun bot (bring your own Factorio)";
              mainProgram = "fbot-speedrun";
              platforms = lib.platforms.linux;
            };
          };

          # The CI job, reproduced: format, lint, the fast tests with the
          # coverage floor from pyproject.toml.
          ciCheck = pkgs.stdenvNoCC.mkDerivation {
            name = "factorio-bot-ci";
            src = srcFor (
              fs.unions [
                botFiles
                ./tests
                ./live/runs # tracked lab measurements the tests replay
              ]
            );
            # The bot's tools too: the video tests run a real ffmpeg, as the
            # ubuntu runner provides one.
            nativeBuildInputs = [
              (python.withPackages (p: botPythonPackages p ++ devPythonPackages p))
              pkgs.ruff
            ]
            ++ botTools;
            dontBuild = true;
            doCheck = true;
            checkPhase = ''
              runHook preCheck
              export HOME=$TMPDIR
              ruff format --check .
              ruff check --no-cache .
              python -m pytest -p no:cacheprovider -m "not game and not slow" --cov -q
              runHook postCheck
            '';
            installPhase = "touch $out";
          };
        in
        {
          inherit
            planner
            speedrun
            botPython
            botPythonPackages
            devPythonPackages
            botTools
            ciCheck
            ;
        };
    in
    {
      packages = forAllSystems (
        pkgs:
        let
          s = perSystem pkgs;
        in
        {
          default = s.planner;
          factorio-bot = s.planner;
          inherit (s) speedrun;
        }
      );

      apps = forAllSystems (
        pkgs:
        let
          s = perSystem pkgs;
          app = drv: name: {
            type = "app";
            program = "${drv}/bin/${name}";
            meta.description = drv.meta.description;
          };
        in
        {
          default = app s.planner "factorio-bot";
          speedrun = app s.speedrun "fbot-speedrun";
        }
      );

      devShells = forAllSystems (
        pkgs:
        let
          s = perSystem pkgs;
        in
        {
          default = pkgs.mkShell {
            packages = [
              (pkgs.python3.withPackages (p: s.botPythonPackages p ++ s.devPythonPackages p))
              pkgs.ruff
              pkgs.uv
            ]
            ++ s.botTools;
            # The host's ambient LD_LIBRARY_PATH (an old alsa-lib) breaks
            # `import cv2` and the full ffmpeg; nix binaries carry their own.
            shellHook = ''
              unset LD_LIBRARY_PATH
            '';
          };
        }
      );

      checks = forAllSystems (
        pkgs:
        let
          s = perSystem pkgs;
        in
        {
          ci = s.ciCheck;
          inherit (s) planner speedrun;
        }
      );

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
