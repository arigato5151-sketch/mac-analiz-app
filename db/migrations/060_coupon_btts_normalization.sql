BEGIN;

-- Compare both sides using the same Turkish I normalization.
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
    normalized TEXT := public.coupon_market_lower(btrim(p_market));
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
    ELSIF normalized = public.coupon_market_lower(format('maç sonucu 1 · %s', p_home_name)) THEN
        RETURN jsonb_build_object('kind', 'result', 'outcome', 'home');
    ELSIF normalized = public.coupon_market_lower(format('maç sonucu 2 · %s', p_away_name)) THEN
        RETURN jsonb_build_object('kind', 'result', 'outcome', 'away');
    ELSIF normalized IN (
        public.coupon_market_lower('karşılıklı gol · var'),
        public.coupon_market_lower('karşılıklı gol var')
    ) THEN
        RETURN jsonb_build_object('kind', 'btts', 'outcome', 'yes');
    ELSIF normalized IN (
        public.coupon_market_lower('karşılıklı gol · yok'),
        public.coupon_market_lower('karşılıklı gol yok')
    ) THEN
        RETURN jsonb_build_object('kind', 'btts', 'outcome', 'no');
    END IF;

    parts := regexp_match(normalized, '^tam skor ([0-9]+)[–-]([0-9]+)$');
    IF parts IS NOT NULL THEN
        RETURN jsonb_build_object(
            'kind', 'exact_score',
            'home_score', parts[1]::INTEGER,
            'away_score', parts[2]::INTEGER
        );
    END IF;
    parts := regexp_match(normalized, '^([0-9]+,[0-9]+) gol (üst|alt)$');
    IF parts IS NOT NULL THEN
        RETURN jsonb_build_object(
            'kind', 'total_goals',
            'line', replace(parts[1], ',', '.')::NUMERIC,
            'outcome', parts[2]
        );
    END IF;
    parts := regexp_match(normalized, '^(.+?) (0,5|1,5|2,5) gol (üst|alt)$');
    IF parts IS NOT NULL THEN
        IF parts[1] = public.coupon_market_lower(p_home_name) THEN
            side := 'home';
        ELSIF parts[1] = public.coupon_market_lower(p_away_name) THEN
            side := 'away';
        ELSE
            RETURN NULL;
        END IF;
        RETURN jsonb_build_object(
            'kind', 'team_goals',
            'side', side,
            'team_id', CASE WHEN side = 'home' THEN p_home_team_id ELSE p_away_team_id END,
            'line', replace(parts[2], ',', '.')::NUMERIC,
            'outcome', parts[3]
        );
    END IF;

    IF normalized = public.coupon_market_lower(format('%s kazanır ve kg yok', p_home_name)) THEN
        RETURN jsonb_build_object('kind', 'combined', 'outcome', 'home_win_away_zero');
    ELSIF normalized = public.coupon_market_lower(format('%s kazanır ve kg yok', p_away_name)) THEN
        RETURN jsonb_build_object('kind', 'combined', 'outcome', 'away_win_home_zero');
    ELSIF normalized = public.coupon_market_lower(format('%s kazanır ve 2,5 üst', p_home_name)) THEN
        RETURN jsonb_build_object('kind', 'combined', 'outcome', 'home_win_over_2_5');
    ELSIF normalized = public.coupon_market_lower(format('%s kazanır ve 2,5 üst', p_away_name)) THEN
        RETURN jsonb_build_object('kind', 'combined', 'outcome', 'away_win_over_2_5');
    END IF;
    RETURN NULL;
END;
$function$;

-- CREATE OR REPLACE preserves the existing owner and restricted execution grants.
DO $check$
BEGIN
    IF public.coupon_market_settlement('Karşılıklı gol · Var', 'A', 'B', 1, 2)
            IS DISTINCT FROM '{"kind":"btts","outcome":"yes"}'::jsonb
       OR public.coupon_market_settlement('Karşılıklı gol · Yok', 'A', 'B', 1, 2)
            IS DISTINCT FROM '{"kind":"btts","outcome":"no"}'::jsonb
       OR public.coupon_market_settlement('KARŞILIKLI GOL VAR', 'A', 'B', 1, 2)
            IS DISTINCT FROM '{"kind":"btts","outcome":"yes"}'::jsonb
       OR public.coupon_market_settlement('karşilikli gol yok', 'A', 'B', 1, 2)
            IS DISTINCT FROM '{"kind":"btts","outcome":"no"}'::jsonb
       OR public.coupon_market_settlement('Karşılıklı gol · Hatalı', 'A', 'B', 1, 2)
            IS NOT NULL THEN
        RAISE EXCEPTION 'Unexpected BTTS settlement';
    END IF;
END;
$check$;

COMMIT;
