# Trajectory fixtures

Made by vamos (`generate.py`), the simulator, so that demeteor's tests need neither vamos nor a
generator of their own. Each `*-job.yaml` is what the solver gets, and each `*-truth.yaml` is what it
should find. Regenerate them from a vamos checkout beside this one:

    D=../demeteor/tests/trajectory/data
    uv run --no-sync python generate.py config/meteors/ago-arbo.yaml config/observers/{ago,arbo,knm}.yaml \
        --seed 11 --fps 15 --offsets 0 0.5 -0.3 -o $D/linear-job.yaml -t $D/linear-truth.yaml
    uv run --no-sync python generate.py config/meteors/ablating-gram.yaml config/observers/{ago,arbo,knm,vaz}.yaml \
        --seed 12 --fps 15 --offsets 0 -0.2 0.4 0.1 -o $D/ablation-job.yaml -t $D/ablation-truth.yaml

- `linear`: constant velocity, 30 km/s, three AMOS stations in Slovakia; exactly the solver's model.
- `ablation`: one gram at 32.5 km/s through the 1976 standard atmosphere, decelerating at the end;
  four stations. The solver's constant speed is the wrong model here, on purpose.

Both: noise 0.02 degrees on the sky, given to the solver as `sigma`; clock offsets as listed.
