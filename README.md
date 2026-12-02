# WilCore Triage Gateway

Commercial AI routing and billing gateway powered by calibrated LightGBM scoring (`motor_v2`) and SQLite API key metering.

## Environment Variables
- `WILCORE_ADMIN_KEY`: Admin bearer token for `/v1/keys` and administrative actions.
- `MOTOR_V2_PATH`: Path to the trained `motor_v2.joblib` artifact.
