# {{name}}: how the data is generated

Describe the data source named by `adapter` in [../plan/plan.yaml](../plan/plan.yaml). For a simulated
experiment, describe [simulator.py](simulator.py); for observed data, the source tables. See
`experiments/coupon_30d_retention/data/data_generation.md` for a complete example.

## Who calls the data source, and when

TODO: which pipeline step calls snapshot, observe and truth, with how many users and which seed, and the
file each call is saved as. The pipeline saves every generated table in this experiment's
`data/<release>/` folder.

## User snapshot

TODO: how each feature and segment is drawn or read.

## The planted response (the "truth")

TODO: how the treatment changes the outcome, by user. Write "none" for observed data.

## Outcomes of one assignment

TODO: delivery, outcome, cost and label timing.

## Online test data

TODO: how the online test cohort is generated or collected.

## Limits of this data

TODO: what results on this data can and cannot show.
