-- Limit accidental feedback floods per anonymous Streamlit session.
BEGIN;

CREATE INDEX idx_ai_analysis_feedback_session_created
    ON public.ai_analysis_feedback(session_id, created_at DESC);

CREATE OR REPLACE FUNCTION public.limit_ai_analysis_feedback_per_session()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, public
AS $function$
DECLARE
    recent_feedback_count INTEGER;
BEGIN
    PERFORM pg_advisory_xact_lock(hashtextextended(NEW.session_id::TEXT, 0));

    SELECT COUNT(*)
      INTO recent_feedback_count
      FROM public.ai_analysis_feedback AS feedback
     WHERE feedback.session_id = NEW.session_id
       AND feedback.created_at >= NOW() - INTERVAL '1 hour';

    IF recent_feedback_count >= 30 THEN
        RAISE EXCEPTION 'AI feedback session limit exceeded'
            USING ERRCODE = 'P0001';
    END IF;

    RETURN NEW;
END;
$function$;

CREATE TRIGGER limit_ai_analysis_feedback_per_session
    BEFORE INSERT ON public.ai_analysis_feedback
    FOR EACH ROW
    EXECUTE FUNCTION public.limit_ai_analysis_feedback_per_session();

REVOKE ALL ON FUNCTION public.limit_ai_analysis_feedback_per_session() FROM PUBLIC;
REVOKE ALL ON FUNCTION public.limit_ai_analysis_feedback_per_session()
    FROM anon, authenticated;

COMMIT;
