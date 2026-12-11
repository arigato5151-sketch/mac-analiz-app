BEGIN;

-- Coupon creation is a manual allowlist. Saved coupon data remains publicly readable.
CREATE TABLE public.ai_coupon_generators (
    user_id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_by UUID REFERENCES auth.users(id) ON DELETE SET NULL
);

ALTER TABLE public.ai_coupon_generators ENABLE ROW LEVEL SECURITY;
CREATE POLICY ai_coupon_generators_read_self ON public.ai_coupon_generators
    FOR SELECT TO authenticated USING (user_id = (SELECT auth.uid()));
REVOKE ALL ON TABLE public.ai_coupon_generators FROM PUBLIC, anon, authenticated;
GRANT SELECT ON TABLE public.ai_coupon_generators TO authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.ai_coupon_generators TO service_role;

ALTER TABLE public.ai_coupon_runs
    ADD COLUMN generator_user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL;
CREATE INDEX idx_ai_coupon_runs_generator_user_created
    ON public.ai_coupon_runs(generator_user_id, created_at DESC)
    WHERE generator_user_id IS NOT NULL;

CREATE OR REPLACE FUNCTION public.coupon_market_settlement(
    p_market TEXT, p_home_name TEXT, p_away_name TEXT,
    p_home_team_id INTEGER, p_away_team_id INTEGER
)
RETURNS JSONB
LANGUAGE plpgsql
IMMUTABLE
SET search_path = pg_catalog, public
AS $function$
DECLARE
    label TEXT := btrim(p_market);
    normalized TEXT := lower(btrim(p_market));
    parts TEXT[];
    side TEXT;
BEGIN
    IF p_market IS NULL OR p_home_name IS NULL OR p_away_name IS NULL THEN
        RETURN NULL;
    END IF;
    IF normalized IN ('1x', 'x2', '12') THEN
        RETURN jsonb_build_object('kind', 'double_chance', 'outcome', upper(normalized));
    ELSIF normalized = 'beraberlik' THEN
        RETURN jsonb_build_object('kind', 'result', 'outcome', 'draw');
    ELSIF normalized = format('maç sonucu 1 · %s', lower(p_home_name)) THEN
        RETURN jsonb_build_object('kind', 'result', 'outcome', 'home');
    ELSIF normalized = format('maç sonucu 2 · %s', lower(p_away_name)) THEN
        RETURN jsonb_build_object('kind', 'result', 'outcome', 'away');
    ELSIF normalized = 'karşılıklı gol · var' OR normalized = 'karşılıklı gol var' THEN
        RETURN jsonb_build_object('kind', 'btts', 'outcome', 'yes');
    ELSIF normalized = 'karşılıklı gol · yok' OR normalized = 'karşılıklı gol yok' THEN
        RETURN jsonb_build_object('kind', 'btts', 'outcome', 'no');
    END IF;

    parts := regexp_match(label, '^Tam skor ([0-9]+)[–-]([0-9]+)$');
    IF parts IS NOT NULL THEN
        RETURN jsonb_build_object(
            'kind', 'exact_score',
            'home_score', parts[1]::INTEGER,
            'away_score', parts[2]::INTEGER
        );
    END IF;
    parts := regexp_match(label, '^([0-9]+,[0-9]+) gol (üst|alt)$');
    IF parts IS NOT NULL THEN
        RETURN jsonb_build_object(
            'kind', 'total_goals',
            'line', replace(parts[1], ',', '.')::NUMERIC,
            'outcome', lower(parts[2])
        );
    END IF;
    parts := regexp_match(label, '^(.+?) (0,5|1,5|2,5) gol (üst|alt)$');
    IF parts IS NOT NULL THEN
        IF lower(parts[1]) = lower(p_home_name) THEN
            side := 'home';
        ELSIF lower(parts[1]) = lower(p_away_name) THEN
            side := 'away';
        ELSE
            RETURN NULL;
        END IF;
        RETURN jsonb_build_object(
            'kind', 'team_goals',
            'side', side,
            'team_id', CASE WHEN side = 'home' THEN p_home_team_id ELSE p_away_team_id END,
            'line', replace(parts[2], ',', '.')::NUMERIC,
            'outcome', lower(parts[3])
        );
    END IF;

    IF normalized = format('%s kazanır ve kg yok', lower(p_home_name)) THEN
        RETURN jsonb_build_object('kind', 'combined', 'outcome', 'home_win_away_zero');
    ELSIF normalized = format('%s kazanır ve kg yok', lower(p_away_name)) THEN
        RETURN jsonb_build_object('kind', 'combined', 'outcome', 'away_win_home_zero');
    ELSIF normalized = format('%s kazanır ve 2,5 üst', lower(p_home_name)) THEN
        RETURN jsonb_build_object('kind', 'combined', 'outcome', 'home_win_over_2_5');
    ELSIF normalized = format('%s kazanır ve 2,5 üst', lower(p_away_name)) THEN
        RETURN jsonb_build_object('kind', 'combined', 'outcome', 'away_win_over_2_5');
    END IF;
    RETURN NULL;
END;
$function$;

CREATE OR REPLACE FUNCTION public.coupon_market_family(p_settlement JSONB)
RETURNS TEXT
LANGUAGE sql
IMMUTABLE
SET search_path = pg_catalog, public
AS $function$
    SELECT CASE p_settlement->>'kind'
        WHEN 'double_chance' THEN 'double_chance'
        WHEN 'result' THEN 'match_result'
        WHEN 'total_goals' THEN 'total_goals'
        WHEN 'team_goals' THEN 'team_goals'
        WHEN 'btts' THEN 'btts'
        WHEN 'combined' THEN 'combined'
        WHEN 'exact_score' THEN 'score'
        ELSE 'other'
    END
$function$;

REVOKE ALL ON FUNCTION public.coupon_market_settlement(TEXT, TEXT, TEXT, INTEGER, INTEGER)
    FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.coupon_market_family(JSONB)
    FROM PUBLIC, anon, authenticated;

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
    current_user_id UUID := auth.uid();
    expected_settlement JSONB;
    expected_market_family TEXT;
BEGIN
    IF current_user_id IS NULL OR NOT EXISTS (
        SELECT 1 FROM public.ai_coupon_generators AS generator
        WHERE generator.user_id = current_user_id
    ) THEN
        RAISE EXCEPTION 'AI coupon generation is restricted to authorized users';
    END IF;

    IF p_request_id IS NULL OR p_session_id IS NULL OR p_coupon_date IS NULL
       OR p_ai_model IS NULL OR p_ai_model NOT IN (
            'Google Gemini: gemini-3.8-flash',
            'Groq: openai/gpt-oss-20b',
            'NVIDIA NIM: nvidia/nemotron-3-ultra-550b-a55b'
       )
       OR jsonb_typeof(p_coupons) <> 'array' OR jsonb_array_length(p_coupons) <> 2 THEN
        RAISE EXCEPTION 'Invalid AI coupon request';
    END IF;

    PERFORM pg_advisory_xact_lock(hashtextextended(current_user_id::TEXT, 0));

    IF EXISTS (
        SELECT 1 FROM public.ai_coupon_runs AS run WHERE run.request_id = p_request_id
    ) THEN
        RETURN QUERY
        SELECT run.id, run.variant FROM public.ai_coupon_runs AS run
        WHERE run.request_id = p_request_id ORDER BY run.variant;
        RETURN;
    END IF;

    SELECT COUNT(*) INTO created_coupon_count
    FROM public.ai_coupon_runs AS run
    WHERE run.generator_user_id = current_user_id
      AND run.created_at >= NOW() - INTERVAL '1 hour';
    IF created_coupon_count >= 30 THEN
        RAISE EXCEPTION 'AI coupon generation user limit exceeded';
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

        INSERT INTO public.ai_coupon_runs(
            request_id, session_id, generator_user_id, coupon_date, variant, ai_model
        ) VALUES (
            p_request_id, p_session_id, current_user_id, p_coupon_date, current_variant, p_ai_model
        ) RETURNING id INTO current_coupon_id;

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
               OR (pick->>'probability')::NUMERIC >= 1 THEN
                RAISE EXCEPTION 'Invalid AI coupon selection';
            END IF;

            SELECT public.coupon_market_settlement(
                    pick->>'market', home.name, away.name, match.home_team_id, match.away_team_id
                ),
                public.coupon_market_family(public.coupon_market_settlement(
                    pick->>'market', home.name, away.name, match.home_team_id, match.away_team_id
                ))
            INTO expected_settlement, expected_market_family
            FROM public.matches AS match
            JOIN public.teams AS home ON home.id = match.home_team_id
            JOIN public.teams AS away ON away.id = match.away_team_id
            WHERE match.id = (pick->>'match_id')::INTEGER;

            IF expected_settlement IS NULL
               OR pick->'settlement' <> expected_settlement
               OR pick->>'market_family' <> expected_market_family THEN
                RAISE EXCEPTION 'Coupon settlement or market family does not match its market';
            END IF;

            SELECT EXISTS (
                SELECT 1
                FROM public.matches AS match
                JOIN public.teams AS home ON home.id = match.home_team_id
                JOIN public.teams AS away ON away.id = match.away_team_id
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
                                  cache.analysis_json->'forecast', pick->>'market', home.name, away.name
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
                pick->>'candidate_id', pick->>'market', expected_market_family,
                (pick->>'probability')::NUMERIC, pick->>'source_reason',
                pick->>'reason', expected_settlement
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

REVOKE ALL ON FUNCTION public.create_ai_coupon_runs(UUID, UUID, DATE, TEXT, JSONB)
    FROM PUBLIC, anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.create_ai_coupon_runs(UUID, UUID, DATE, TEXT, JSONB)
    TO authenticated;

COMMIT;
