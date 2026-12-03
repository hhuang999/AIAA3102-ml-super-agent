# Classification task

Predict whether a driver would accept an offered coupon, where 1 = accept and 0 = decline. Load feature arrays with np.load(path, allow_pickle=True) and use the test set only for final evaluation, reporting test accuracy.

Classes: [0, 1]. Target: `label`.
Features: temperature, time, coupon, expiration, gender, age, maritalStatus, has_children, education, occupation, income, Bar, CoffeeHouse, CarryAway, RestaurantLessThan20, Restaurant20To50, toCoupon_GEQ5min, toCoupon_GEQ15min, toCoupon_GEQ25min, direction_same, direction_opp. IDs identify rows only; do not use them as predictive features.

The task data is available as `./data`.
- train.csv: labeled development data.
- val.csv: labeled development validation data, in the original provided split.
- test.csv: final evaluation features only; never train or select solutions on this split.
- sample_predictions.csv: all final IDs and exact required prediction columns. Values are placeholders.

Validation policy (provisional core_default): use the Core's default internal validation behavior on allowed development data. The adapter does not resplit or merge train/val. The Core may combine development rows under its default behavior; record the actual validation strategy in the solution.

Metric: accuracy = correctly classified rows / evaluated rows, higher is better. Prediction columns exactly `id,label`; `label` must be a class label from [0, 1], not a probability. Include every test ID exactly once. Save ./out/predictions.csv with no dataframe index.

## Task and metric alignment rules
- Every solution must target the official task and the official metric stated above.
- Local validation must evaluate the same task as the final prediction.
- The printed validation score must be computed with the official metric's definition, or an equivalent implementation.
- Do not simplify the task into an easier proxy objective to obtain a higher local score.
- Do not use a proxy metric as the main score for comparing solutions.