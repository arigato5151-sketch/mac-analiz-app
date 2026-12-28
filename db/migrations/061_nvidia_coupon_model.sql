BEGIN;

-- Change only the NVIDIA entry, retaining the existing authorization,
-- validation, ownership and execution privileges of the coupon RPC.
DO $migration$
DECLARE
    rpc regprocedure := 'public.create_ai_coupon_runs(uuid,uuid,date,text,jsonb)'::regprocedure;
    original text := pg_get_functiondef(rpc);
    old_label text := quote_literal('NVIDIA NIM: nvidia/nemotron-3-ultra-550b-a55b');
    new_label text := quote_literal('NVIDIA NIM: nvidia/nemotron-3.5-lightning-30b-a3b');
    updated text := replace(original, old_label, new_label);
BEGIN
    IF array_length(string_to_array(original, old_label), 1) IS DISTINCT FROM 2
       OR strpos(original, new_label) > 0 THEN
        RAISE EXCEPTION 'Unexpected NVIDIA coupon model allowlist';
    END IF;
    EXECUTE updated;
    IF pg_get_functiondef(rpc) IS DISTINCT FROM updated THEN
        RAISE EXCEPTION 'Unexpected change in coupon RPC definition';
    END IF;
END;
$migration$;

COMMIT;
