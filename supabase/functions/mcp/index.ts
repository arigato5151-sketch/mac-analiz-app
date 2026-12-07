import 'jsr:@supabase/functions-js/edge-runtime.d.ts'

import { createMcpHandler, McpServer } from 'npm:@modelcontextprotocol/server@^2.0.0'
import { createClient } from 'npm:@supabase/supabase-js@^2.57.0'
import { z } from 'npm:zod@^4.3.6'

const supabaseUrl = Deno.env.get('SUPABASE_URL')
const anonKey = Deno.env.get('SUPABASE_ANON_KEY')
if (!supabaseUrl || !anonKey) throw new Error('SUPABASE_URL and SUPABASE_ANON_KEY are required')

// Deliberately use the public anon key. RLS remains the final access boundary.
const db = createClient(supabaseUrl, anonKey, {
  auth: { persistSession: false, autoRefreshToken: false, detectSessionInUrl: false },
})

type Row = Record<string, unknown>
const jsonResult = (data: unknown) => ({
  content: [{ type: 'text' as const, text: JSON.stringify(data) }],
})
const failResult = (message: string) => jsonResult({ error: message })
const asIdList = (ids: number[]) => [...new Set(ids)].join(',')

async function enrichMatches(rows: Row[]) {
  const teamIds = [...new Set(rows.flatMap((r) => [Number(r.home_team_id), Number(r.away_team_id)]))]
  const leagueIds = [...new Set(rows.map((r) => Number(r.league_id)))]
  const [{ data: teams }, { data: leagues }] = await Promise.all([
    teamIds.length ? db.from('teams').select('id,name').in('id', teamIds) : Promise.resolve({ data: [] }),
    leagueIds.length ? db.from('leagues').select('id,name,country').in('id', leagueIds) : Promise.resolve({ data: [] }),
  ])
  const teamNames = new Map((teams ?? []).map((t) => [Number(t.id), t.name]))
  const leagueNames = new Map((leagues ?? []).map((l) => [Number(l.id), { name: l.name, country: l.country }]))
  return rows.map((r) => ({
    ...r,
    home_team: teamNames.get(Number(r.home_team_id)) ?? null,
    away_team: teamNames.get(Number(r.away_team_id)) ?? null,
    league: leagueNames.get(Number(r.league_id)) ?? null,
  }))
}

const handler = createMcpHandler(() => {
  const server = new McpServer({ name: 'mac-analiz-mcp', version: '0.1.0' })

  server.registerTool('search_matches', {
    title: 'Maç ara',
    description: 'Belirli bir İstanbul tarihindeki maçları, isteğe bağlı takım veya lig filtresiyle bulur. En fazla 20 kayıt döndürür.',
    inputSchema: z.object({
      date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional().describe('YYYY-MM-DD; varsayılan İstanbul bugün'),
      team_name: z.string().trim().min(2).max(80).optional(),
      league_id: z.number().int().positive().optional(),
      limit: z.number().int().min(1).max(20).default(10),
    }),
  }, async ({ date, team_name, league_id, limit }) => {
    try {
      const day = date ?? new Intl.DateTimeFormat('en-CA', { timeZone: 'Europe/Istanbul' }).format(new Date())
      const start = new Date(`${day}T00:00:00+03:00`).toISOString()
      const end = new Date(new Date(`${day}T00:00:00+03:00`).getTime() + 86400000).toISOString()
      let teamIds: number[] | undefined
      if (team_name) {
        const { data: teams, error } = await db.from('teams').select('id').ilike('name', `%${team_name}%`).limit(20)
        if (error) throw error
        teamIds = (teams ?? []).map((t) => Number(t.id))
        if (!teamIds.length) return jsonResult({ date: day, matches: [] })
      }
      let query = db.from('matches')
        .select('id,league_id,home_team_id,away_team_id,match_date,status,home_score,away_score')
        .gte('match_date', start).lt('match_date', end).order('match_date', { ascending: true }).limit(limit)
      if (league_id) query = query.eq('league_id', league_id)
      if (teamIds) {
        const ids = asIdList(teamIds)
        query = query.or(`home_team_id.in.(${ids}),away_team_id.in.(${ids})`)
      }
      const { data, error } = await query
      if (error) throw error
      return jsonResult({ date: day, matches: await enrichMatches(data ?? []) })
    } catch (error) { return failResult(error instanceof Error ? error.message : 'Maç araması başarısız oldu') }
  })

  server.registerTool('get_match_analysis', {
    title: 'Maç analizini getir',
    description: 'Maçın herkese açık temel bilgilerini ve önceden hazırlanmış analiz önbelleğini döndürür.',
    inputSchema: z.object({ match_id: z.number().int().positive() }),
  }, async ({ match_id }) => {
    try {
      const [{ data: match, error: matchError }, { data: analysis, error: analysisError }] = await Promise.all([
        db.from('matches').select('id,league_id,home_team_id,away_team_id,match_date,status,home_score,away_score').eq('id', match_id).maybeSingle(),
        db.from('match_analysis_cache').select('match_id,model_version,calculated_at,analysis_json').eq('match_id', match_id).maybeSingle(),
      ])
      if (matchError) throw matchError
      if (analysisError) throw analysisError
      if (!match) return jsonResult({ error: 'Maç bulunamadı' })
      const [enriched] = await enrichMatches([match])
      return jsonResult({ match: enriched, analysis: analysis ?? null })
    } catch (error) { return failResult(error instanceof Error ? error.message : 'Analiz alınamadı') }
  })

  server.registerTool('compare_market_odds', {
    title: 'Piyasa oranlarını karşılaştır',
    description: 'Bir maç için herkese açık normalize edilmiş oran kayıtlarını en yeniden eskiye döndürür. Bu bilgi tahmin veya bahis önerisi değildir.',
    inputSchema: z.object({ match_id: z.number().int().positive(), limit: z.number().int().min(1).max(50).default(25) }),
  }, async ({ match_id, limit }) => {
    try {
      const { data, error } = await db.from('nesine_market_quotes')
        .select('match_id,market_code,market_name,selection_code,selection_name,odd,captured_at')
        .eq('match_id', match_id).order('captured_at', { ascending: false }).limit(limit)
      if (error) throw error
      return jsonResult({ match_id, quotes: data ?? [], note: 'Oran bilgisi finansal veya bahis tavsiyesi değildir.' })
    } catch (error) { return failResult(error instanceof Error ? error.message : 'Oranlar alınamadı') }
  })

  server.registerTool('get_team_form', {
    title: 'Takımın son maçlarını getir',
    description: 'Tamamlanmış maçlardan takımın son performansını hesaplar; özel team_form veya predictions tablolarını kullanmaz.',
    inputSchema: z.object({ team_id: z.number().int().positive(), limit: z.number().int().min(1).max(10).default(5) }),
  }, async ({ team_id, limit }) => {
    try {
      const { data: team, error: teamError } = await db.from('teams').select('id,name').eq('id', team_id).maybeSingle()
      if (teamError) throw teamError
      if (!team) return jsonResult({ error: 'Takım bulunamadı' })
      const { data: rows, error } = await db.from('matches')
        .select('id,home_team_id,away_team_id,match_date,home_score,away_score,status')
        .eq('status', 'finished').not('home_score', 'is', null).not('away_score', 'is', null)
        .or(`home_team_id.eq.${team_id},away_team_id.eq.${team_id}`)
        .order('match_date', { ascending: false }).limit(limit)
      if (error) throw error
      const matches = (rows ?? []).map((r) => {
        const isHome = Number(r.home_team_id) === team_id
        const scored = Number(isHome ? r.home_score : r.away_score)
        const conceded = Number(isHome ? r.away_score : r.home_score)
        return { ...r, result: scored > conceded ? 'W' : scored < conceded ? 'L' : 'D', goals_for: scored, goals_against: conceded }
      })
      return jsonResult({ team, matches, summary: { played: matches.length, wins: matches.filter((m) => m.result === 'W').length, draws: matches.filter((m) => m.result === 'D').length, losses: matches.filter((m) => m.result === 'L').length } })
    } catch (error) { return failResult(error instanceof Error ? error.message : 'Takım formu alınamadı') }
  })

  return server
})

Deno.serve((req) => handler.fetch(req))
