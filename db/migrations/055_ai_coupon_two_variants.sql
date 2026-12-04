BEGIN;

CREATE OR REPLACE FUNCTION public.create_ai_coupon_runs(
    p_request_id UUID,
    p_session_id UUID,
    p_coupon_date DATE,
    p_ai_model TEXT,
    p_coupons JSONB
)
RETURNS TABLE(coupon_id BIGINT, variant TEXT)
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public
AS $function$
DECLARE
    coupon JSONB;
    pick JSONB;
    current_coupon_id BIGINT;
    current_variant TEXT;
    selection_count INTEGER;
    distinct_match_count INTEGER;
    matched_fixture BOOLEAN;
    created_coupon_count INTEGER;
BEGIN
    IF p_request_id IS NULL OR p_session_id IS NULL OR p_coupon_date IS NULL
       OR p_ai_model IS NULL OR char_length(p_ai_model) NOT BETWEEN 1 AND 100
       OR jsonb_typeof(p_coupons) <> 'array' OR jsonb_array_length(p_coupons) <> 2 THEN
        RAISE EXCEPTION 'Invalid AI coupon request';
    END IF;

    PERFORM pg_advisory_xact_lock(hashtextextended(p_session_id::TEXT, 0));

    IF EXISTS (
        SELECT 1 FROM public.ai_coupon_runs AS run WHERE run.request_id = p_request_id
    ) THEN
        RETURN QUERY
        SELECT run.id, run.variant FROM public.ai_coupon_runs AS run
        WHERE run.request_id = p_request_id ORDER BY run.variant;
        RETURN;
    END IF;

    SELECT COUNT(*) INTO created_coupon_count FROM public.ai_coupon_runs AS run
    WHERE run.session_id = p_session_id AND run.created_at >= NOW() - INTERVAL '1 hour';
    IF created_coupon_count >= 30 THEN
        RAISE EXCEPTION 'AI coupon generation session limit exceeded';
    END IF;

    FOR coupon IN SELECT value FROM jsonb_array_elements(p_coupons)
    LOOP
        current_variant := coupon->>'variant';
        IF current_variant NOT IN ('balanced', 'mixed')
           OR jsonb_typeof(coupon->'picks') <> 'array'
           OR jsonb_array_length(coupon->'picks') NOT BETWEEN 2 AND 10 THEN
            RAISE EXCEPTION 'Invalid AI coupon variant or selection count';
        END IF;

        SELECT COUNT(*), COUNT(DISTINCT (value->>'match_id'))
        INTO selection_count, distinct_match_count
        FROM jsonb_array_elements(coupon->'picks');
        IF selection_count <> distinct_match_count THEN
            RAISE EXCEPTION 'A coupon may contain only one selection per match';
        END IF;

        INSERT INTO public.ai_coupon_runs(request_id, session_id, coupon_date, variant, ai_model)
        VALUES (p_request_id, p_session_id, p_coupon_date, current_variant, p_ai_model)
        RETURNING id INTO current_coupon_id;

        FOR pick IN SELECT value FROM jsonb_array_elements(coupon->'picks')
        LOOP
            IF jsonb_typeof(pick->'match_id') <> 'number'
               OR jsonb_typeof(pick->'settlement') <> 'object'
               OR pick->>'candidate_id' IS NULL
               OR char_length(pick->>'candidate_id') > 300
               OR pick->>'market' IS NULL
               OR char_length(pick->>'market') NOT BETWEEN 1 AND 160
               OR pick->>'market_family' IS NULL
               OR char_length(pick->>'market_family') NOT BETWEEN 1 AND 48
               OR pick->>'reason' IS NULL
               OR char_length(pick->>'reason') NOT BETWEEN 1 AND 300
               OR pick->>'source_reason' IS NULL
               OR char_length(pick->>'source_reason') > 300
               OR jsonb_typeof(pick->'probability') <> 'number'
               OR (pick->>'probability')::NUMERIC <= 0
               OR (pick->>'probability')::NUMERIC >= 1
               OR pick->'settlement'->>'kind' NOT IN (
                    'result', 'double_chance', 'btts', 'total_goals',
                    'team_goals', 'combined', 'exact_score'
               ) THEN
                RAISE EXCEPTION 'Invalid AI coupon selection';
            END IF;

            SELECT EXISTS (
                SELECT 1
                FROM public.matches AS match
                JOIN public.match_analysis_cache AS cache ON cache.match_id = match.id
                WHERE match.id = (pick->>'match_id')::INTEGER
                  AND (match.match_date AT TIME ZONE 'Europe/Istanbul')::DATE = p_coupon_date
                  AND match.status IN ('scheduled', 'live')
                  AND NULLIF(cache.analysis_json->>'ai_analysis', '') IS NOT NULL
                  AND (
                      EXISTS (
                          SELECT 1
                          FROM jsonb_array_elements(
                              (CASE
                                  WHEN jsonb_typeof(cache.analysis_json->'ai_risk_selections'->'low') = 'array'
                                  THEN cache.analysis_json->'ai_risk_selections'->'low'
                                  ELSE '[]'::JSONB
                              END)
                              ||
                              (CASE
                                  WHEN jsonb_typeof(cache.analysis_json->'ai_risk_selections'->'medium') = 'array'
                                  THEN cache.analysis_json->'ai_risk_selections'->'medium'
                                  ELSE '[]'::JSONB
                              END)
                          ) AS recommendation(value)
                          WHERE recommendation.value->>'market' = pick->>'market'
                            AND (recommendation.value->>'model_probability')::NUMERIC
                                = (pick->>'probability')::NUMERIC
                            AND COALESCE(recommendation.value->>'reason', '') = pick->>'source_reason'
                      )
                      OR (
                          pick->>'candidate_id' = match.id::TEXT || ':' ||
                              left(encode(extensions.digest(convert_to(pick->>'market', 'UTF8'), 'sha256'), 'hex'), 16)
                          AND abs(
                              public.ai_coupon_model_market_probability(
                                  cache.analysis_json->'forecast',
                                  pick->>'market',
                                  (SELECT home.name FROM public.teams AS home WHERE home.id = match.home_team_id),
                                  (SELECT away.name FROM public.teams AS away WHERE away.id = match.away_team_id)
                              ) - (pick->>'probability')::NUMERIC
                          ) <= 0.0000001
                      )
                  )
            ) INTO matched_fixture;
            IF NOT matched_fixture THEN
                RAISE EXCEPTION 'Coupon selection does not match a cached AI recommendation or model market';
            END IF;

            INSERT INTO public.ai_coupon_selections(
                coupon_id, match_id, candidate_id, market, market_family,
                model_probability, source_reason, ai_reason, settlement
            ) VALUES (
                current_coupon_id, (pick->>'match_id')::INTEGER,
                pick->>'candidate_id', pick->>'market', pick->>'market_family',
                (pick->>'probability')::NUMERIC, pick->>'source_reason',
                pick->>'reason', pick->'settlement'
            );
        END LOOP;

        coupon_id := current_coupon_id;
        variant := current_variant;
        RETURN NEXT;
    END LOOP;

    IF (SELECT COUNT(DISTINCT run.variant) FROM public.ai_coupon_runs AS run
        WHERE run.request_id = p_request_id) <> 2 THEN
        RAISE EXCEPTION 'Exactly two unique coupon variants are required';
    END IF;
    IF (
        SELECT COUNT(DISTINCT coupon_signature)
        FROM (
            SELECT ARRAY_AGG(selection.candidate_id ORDER BY selection.candidate_id) AS coupon_signature
            FROM public.ai_coupon_runs AS run
            JOIN public.ai_coupon_selections AS selection ON selection.coupon_id = run.id
            WHERE run.request_id = p_request_id
            GROUP BY run.id
        ) AS signatures
    ) <> 2 THEN
        RAISE EXCEPTION 'AI coupon variants must have different selections';
    END IF;
END;
$function$;

REVOKE ALL ON FUNCTION public.create_ai_coupon_runs(UUID, UUID, DATE, TEXT, JSONB) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.create_ai_coupon_runs(UUID, UUID, DATE, TEXT, JSONB) TO anon, authenticated, service_role;

COMMIT;
