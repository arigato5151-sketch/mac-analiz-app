# SQL migrations

Each numbered file is immutable once applied. `python -m db.migrations --validate` checks ordering, transaction boundaries, duplicate versions, and unexpected numeric gaps. Version `030` is intentionally reserved and is the only allowed gap; migrations are never renumbered. `--verify-production` also compares every checksum with Supabase's `schema_migrations` ledger.

Apply a new migration in this order:

1. Add one new numbered `.sql` file; never edit an applied file.
2. Run `python -m db.migrations --validate`.
3. Run `python -m db.migrations --manifest` and copy the migration's displayed controller checksum. It is SHA-256 over `Path.read_text(encoding="utf-8")` re-encoded as UTF-8, so Python's universal-newline handling normalizes CRLF and LF to the same `\n` text. Do not use a hash of the raw file bytes.
4. In one Supabase SQL Editor transaction, execute the migration's statements between its top-level `BEGIN;` and `COMMIT;`, then insert its version and checksum into `public.schema_migrations`, and commit once. Do not execute the file's own `COMMIT;` before inserting the ledger row.
5. Run `python -m db.migrations --verify-production`.

For example, the transaction submitted to the SQL Editor has this shape:

```sql
BEGIN;
-- Paste the migration body here, excluding its outer BEGIN; and COMMIT;.
INSERT INTO public.schema_migrations (version, checksum)
VALUES ('041_revoke_dangerous_public_table_acl', '<checksum from --manifest>');
COMMIT;
```

To refresh the repository migration manifest, run `python -m db.migrations --manifest`.

Migration `044_match_shot_possession_history.sql` adds nullable API-Football total shots, shots on target, and possession fields to `matches`. `data_pipeline.fetch_results` fills them alongside xG/xA and corners when provider statistics are available; existing rows are populated gradually by the recent finished-match statistics sync. The AI commentary reports each measure only for matches with an observation and includes its sample size.

Migration `046_expected_metrics_sources.sql` adds per-side source labels for xG and xA and labels existing populated values as `api-football`. New API-Football backfills tag values when they fill a previously empty metric. This lets a future secondary-provider import fill only gaps while retaining the origin of every value.

Migration `047_latest_iddaa_quote_rpc.sql` adds read-only, invoker-security RPCs that return at most one newest IdDaa quote per requested match. The match screen uses the full latest quote; the daily freshness report reads only match IDs and capture times. Both functions are executable by `anon` and `service_role`, and do not expose rows beyond the existing public read policy on `odds_quote_history`.

Migration `048_evaluated_prediction_filter_options.sql` exposes a compact read-only RPC for performance-screen date, model, and league options. The screen applies selected date/model/league filters to `evaluated_prediction_results` in PostgREST instead of downloading and filtering the full view in Python. The RPC uses invoker security and is executable by `anon` and `service_role`.

Migration `045_ai_analysis_feedback.sql` creates an insert-only, anonymous feedback table for AI comment ratings. The UI submits only the match, model version, a SHA-256 hash of the rendered comment, a random Streamlit-session UUID, a helpful/unhelpful vote, and fixed issue codes. Public roles cannot read feedback or store comment text or personal details; service-role access is reserved for aggregate quality review.

Migration `049_limit_ai_feedback_rate.sql` caps feedback inserts at 30 per session UUID per rolling hour. An advisory transaction lock keeps simultaneous requests for the same UUID from bypassing the count. This limits accidental or basic scripted floods without storing IP addresses; it is not a strong identity-based abuse control because a determined caller can generate new UUIDs.

Migration `050_prediction_season_performance.sql` adds the source season to fixtures and exposes it in evaluated prediction results. Existing historical rows stay `NULL` until fixture backfill refreshes them from the upstream league-season field; reports label those rows as unknown rather than guessing a season from the calendar year.

Migration `051_forecast_evaluation_snapshots.sql` stores the latest capture per match, model, and pre-match horizon bucket, including only IdDaa probabilities captured by that forecast time. The public evaluation view exposes those snapshots only after the fixture has a final score.

Migration `052_ai_coupon_tracking.sql` stores the three AI coupon variants and their individual selections, exposes only read access to the public app, and writes through a validated/rate-limited RPC. The results sync settles finished fixtures and updates coupon status. A read-only aggregate view supplies risk-profile and market-family hit rates to later coupon requests after minimum sample thresholds; it does not retrain model weights.

Migration `053_match_odds_diagnostics.sql` stores one IdDaa odds-check result per fixture and Istanbul calendar day. It records whether priced markets were found, a stable reason code when they were not, provider event details, and the check timestamp. The table is service-role only; each new daily check upserts that day's row while retaining prior dates for trend and root-cause analysis.

Migration `055_ai_coupon_two_variants.sql` limits newly generated AI coupons to the balanced and mixed profiles. The RPC accepts exactly those two variants; earlier saved cautious coupons remain available in history.

Migration `056_ai_coupon_authorization_security.sql` keeps saved coupon reads public while requiring a signed-in, allowlisted user to create new coupons. Its RPC derives settlement and market family from the fixture's team names and submitted market, then checks the cached model recommendation. It rate-limits by authenticated user ID and accepts only the three configured production provider/model identifiers. After applying migrations through `056`, add the first authorized account in the SQL Editor using its Supabase Auth user ID:

```sql
INSERT INTO public.ai_coupon_generators(user_id) VALUES ('<auth.users id>');
```

Replace `<auth.users id>` with the user's actual UUID from Supabase Dashboard → Authentication → Users. The account must already exist in Supabase Auth. To authorize another account, insert its UUID the same way; removal is `DELETE FROM public.ai_coupon_generators WHERE user_id = '<auth user UUID>';`.

Migration `057_turkish_coupon_market_normalization.sql` aligns Python and SQL market-name comparison for Turkish `I`, `İ`, and `ı` characters. Deploy migrations `056` and `057` together with their compatible application code, in one maintenance window: apply `056`, then `057`, then make the matching code live. Migration `056` revokes anonymous RPC execution, so coupon creation can fail during a split rollout. Do not enable coupon creation until all three are in place.

In Supabase Dashboard, keep **Authentication → Sessions → Refresh Token Rotation** enabled. The app stores only the refresh token and optional user ID in its seven-day secure, strict same-site browser cookie; access tokens stay in Streamlit's server-side session. A failed rotation clears the cookie and asks the user to sign in again.

Nightly analysis may use the previous 30 days of feedback as style guidance only after at least five votes are present. The pipeline passes aggregate helpful rate and fixed issue-code counts; it does not expose match IDs, session IDs, hashes, or comment text to Gemini. Feedback cannot alter model probabilities or match facts.

The `Confirmed lineups refresh` workflow polls imminent fixtures. It resolves the IdDaa match to an API-Football fixture only when the competition, both home/away team names, kickoff window, and one-to-one candidate check all agree; ambiguous or partial lineups are skipped. API-Football documents lineups as typically appearing 20–40 minutes before kickoff, with competition-dependent coverage, so missing lineups are normal and are never inferred.

The pinned checksums in `tests/fixtures/migration_checksums.json` protect migration source files from accidental edits in local CI. When adding a new migration, add its controller checksum to that fixture; never replace an applied migration's checksum. The production ledger comparison remains authoritative for deployed migrations: changing an applied file makes `--verify-production` report that version in `mismatched` and exit unsuccessfully.

## Nightly match analysis cache

Migration `043_nightly_match_analysis_cache.sql` creates a public-read, service-role-write cache of match forecasts, halftime/corner models, each team's last five completed matches, and AI commentary/risk selections. The `Match statistics sync` workflow refreshes it on its morning and night UTC schedules (06:17 and 23:30 in Istanbul), after fixture and result updates, for fixtures starting in the next 36 hours. It requires the `GOOGLE_API_KEY` Actions secret. The Streamlit card reads this prepared JSON so the commentary and risk selections are visible as soon as the card opens, without waiting for Gemini. If a fixture was added or changed after the last scheduled refresh, its AI sections show that nightly preparation is pending; the card does not call Gemini. The cache table retains upcoming matches; the scheduled job removes rows for past kickoff times before upserting the current cache.

## Production ACL verification

Migration `042_read_only_public_acl_check.sql` adds the read-only `public.verify_public_table_acl()` RPC. It returns one row per remaining effective `TRUNCATE`, `REFERENCES`, `TRIGGER`, or PostgreSQL 17+ `MAINTAIN` privilege for `anon` or `authenticated` on the nine tables governed by migration 041. Execution is revoked from `PUBLIC`, `anon`, and `authenticated`, and granted only to `service_role`. `python -m db.verify_acl` calls it; the workflow runs this step after verifying the migration ledger. The check sends the Supabase URL and service-role key only to that step's process environment and never prints them.

For a manual, seed-free SQL Editor check, both queries should return zero rows:

```sql
SELECT grantee, table_name, privilege_type
FROM information_schema.role_table_grants
WHERE table_schema = 'public'
  AND grantee IN ('anon', 'authenticated')
  AND table_name IN (
      'schema_migrations', 'result_notification_queue', 'notification_log',
      'model_candidates', 'shadow_predictions',
      'shadow_prediction_performance', 'personal_match_workspace',
      'personal_match_decisions', 'bookmaker_odds_snapshots'
  )
  AND privilege_type IN ('TRUNCATE', 'REFERENCES', 'TRIGGER')
ORDER BY grantee, table_name, privilege_type;
```

```sql
SELECT r.grantee, t.table_name, 'MAINTAIN' AS privilege_type
FROM (VALUES ('anon'), ('authenticated')) AS r(grantee)
CROSS JOIN (VALUES
    ('schema_migrations'), ('result_notification_queue'), ('notification_log'),
    ('model_candidates'), ('shadow_predictions'),
    ('shadow_prediction_performance'), ('personal_match_workspace'),
    ('personal_match_decisions'), ('bookmaker_odds_snapshots')
) AS t(table_name)
WHERE current_setting('server_version_num')::integer >= 170000
  AND has_table_privilege(r.grantee::name, format('public.%I', t.table_name), 'MAINTAIN')
ORDER BY r.grantee, t.table_name;
```

The CI workflow enforces repository validation. Its production steps only read the migration ledger and ACL state; they do not apply SQL or insert ledger rows. Production checks run after credentials are available and block later pipeline steps while the repository, ledger, and ACL state disagree.
