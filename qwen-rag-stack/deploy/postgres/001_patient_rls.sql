-- Row-level security by patient_id, for when consultations are persisted.
-- The project has no database yet; this is the policy the API is built for.
--
-- Per request the backend opens a transaction and runs
--     SELECT set_config('app.patient_id', $1, true);   -- true = this transaction only
-- with $1 = request.state.patient_id, which AuthMiddleware has already checked
-- (a patient's own ID, or a patient assigned to the doctor/nurse in the JWT).
-- Without that setting every query sees zero rows.

CREATE ROLE meddies_app LOGIN NOBYPASSRLS;  -- set its password outside this file

CREATE TABLE IF NOT EXISTS patients (
    patient_id  text PRIMARY KEY CHECK (patient_id ~ '^[A-Za-z0-9_-]{1,64}$'),
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS consultations (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    patient_id  text NOT NULL REFERENCES patients (patient_id),
    actor_sub   text NOT NULL,           -- JWT subject (patient, doctor or nurse)
    actor_role  text NOT NULL CHECK (actor_role IN ('patient', 'doctor', 'nurse')),
    request_id  text NOT NULL,
    payload     jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS consultations_patient_idx ON consultations (patient_id, created_at DESC);

ALTER TABLE patients ENABLE ROW LEVEL SECURITY;
ALTER TABLE patients FORCE ROW LEVEL SECURITY;
ALTER TABLE consultations ENABLE ROW LEVEL SECURITY;
ALTER TABLE consultations FORCE ROW LEVEL SECURITY;

CREATE POLICY patients_scope ON patients
    USING (patient_id = current_setting('app.patient_id', true));

CREATE POLICY consultations_scope ON consultations
    USING (patient_id = current_setting('app.patient_id', true))
    WITH CHECK (patient_id = current_setting('app.patient_id', true));

GRANT SELECT ON patients TO meddies_app;
GRANT SELECT, INSERT ON consultations TO meddies_app;
