-- Track the provider for match statistics that can be filled by a secondary source.
BEGIN;

ALTER TABLE public.matches
    ADD COLUMN IF NOT EXISTS home_halftime_score_source TEXT,
    ADD COLUMN IF NOT EXISTS away_halftime_score_source TEXT,
    ADD COLUMN IF NOT EXISTS home_corners_source TEXT,
    ADD COLUMN IF NOT EXISTS away_corners_source TEXT,
    ADD COLUMN IF NOT EXISTS home_shots_source TEXT,
    ADD COLUMN IF NOT EXISTS away_shots_source TEXT,
    ADD COLUMN IF NOT EXISTS home_shots_on_target_source TEXT,
    ADD COLUMN IF NOT EXISTS away_shots_on_target_source TEXT;

UPDATE public.matches
SET home_halftime_score_source = 'api-football'
WHERE home_halftime_score IS NOT NULL AND home_halftime_score_source IS NULL;
UPDATE public.matches
SET away_halftime_score_source = 'api-football'
WHERE away_halftime_score IS NOT NULL AND away_halftime_score_source IS NULL;
UPDATE public.matches
SET home_corners_source = 'api-football'
WHERE home_corners IS NOT NULL AND home_corners_source IS NULL;
UPDATE public.matches
SET away_corners_source = 'api-football'
WHERE away_corners IS NOT NULL AND away_corners_source IS NULL;
UPDATE public.matches
SET home_shots_source = 'api-football'
WHERE home_shots IS NOT NULL AND home_shots_source IS NULL;
UPDATE public.matches
SET away_shots_source = 'api-football'
WHERE away_shots IS NOT NULL AND away_shots_source IS NULL;
UPDATE public.matches
SET home_shots_on_target_source = 'api-football'
WHERE home_shots_on_target IS NOT NULL AND home_shots_on_target_source IS NULL;
UPDATE public.matches
SET away_shots_on_target_source = 'api-football'
WHERE away_shots_on_target IS NOT NULL AND away_shots_on_target_source IS NULL;

COMMIT;
