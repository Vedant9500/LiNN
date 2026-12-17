// Stockfish vs Lily WebUI — served by scripts/stockfish_vs_lily.py (see index.html).
// Talks to the runner over SSE (/events), /state, and POST /control.
const $=id=>document.getElementById(id);
// Filled glyphs for both colors; .P-w/.P-b CSS color + shadow distinguish sides
// (outline glyphs ♔♙… wash out on light squares).
const GLYPH={w:{k:'♚',q:'♛',r:'♜',b:'♝',n:'♞',p:'♟'},b:{k:'♚',q:'♛',r:'♜',b:'♝',n:'♞',p:'♟'}};
let S=null, viewPly=null, anchor=null;
// Result toast (overlay, never in-flow): stays until dismissed or the next
// game starts — a game result is the peak/end moment, not a 5s notification.
let resultKey=null, resultHideTimer=null;
let lastMovesLen=-1; // for auto-scrolling the moves list on new moves (live view only)
const fmtClock=s=>{s=Math.max(0,s);const m=Math.floor(s/60),ss=s-m*60;return m+':'+ss.toFixed(1).padStart(4,'0')};
const fmtInt=n=>n==null?'—':Number(n).toLocaleString('en-US');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
// Middle-truncate long paths so the identifying tail (filename) survives;
// the full path stays reachable via the span's title + Copy button.
const midTrunc=(p,n=56)=>p.length<=n?p:p.slice(0,10)+'…'+p.slice(-(n-11));
// White-perspective eval of a played move (info scores are side-to-move):
// returns {cp} in centipawns or {mate} signed for White, or null without info.
function whiteEvalOf(m){
  const inf=m&&m.info;
  if(!inf||inf.score_val==null)return null;
  const flip=m.color==='b'?-1:1;
  return inf.score_type==='mate'?{mate:flip*inf.score_val}:{cp:flip*inf.score_val};
}
const fmtEvalWhite=e=>{
  if(!e)return'—';
  if(e.mate!=null)return(e.mate>0?'+M':'−M')+Math.abs(e.mate);
  const p=e.cp/100;
  return(e.cp>0?'+':e.cp<0?'−':'')+Math.abs(p).toFixed(2);
};
// SSE liveness: when the feed drops the page must say so (and stop
// extrapolating the thinking clock) instead of freezing mid-table.
let offline=false;
function materialOf(fen){const V={p:1,n:3,b:3,r:5,q:9};let s=0;for(const ch of (fen.split(' ')[0]||'')){const l=ch.toLowerCase();if(l in V)s+=(ch===l?-V[l]:V[l]);}return s;}
function scoreStr(i){if(!i||i.score_val==null)return'—';return i.score_type==='mate'?('mate '+i.score_val):(i.score_val>0?'+':'')+i.score_val+' cp';}
function engineCard(key,name,info,moves){
  const last=[...moves].reverse().find(m=>m.engine===key);
  const d=info||(last?last.info:null);
  const ex=d&&d.extras?d.extras:{};
  const think=S.thinking===key;
  const rows=[];
  const row=(k,v)=>{if(v!=null&&v!=='')rows.push(`<dt>${k}</dt><dd>${v}</dd>`)};
  // Shared rows render a placeholder rather than vanishing when one
  // engine doesn't report a field (Lily Mode C sends no hashfull), so
  // the two cards' rows stay in register.
  const dd=d||(last?last.info:null);
  if(dd){
    row('depth',(dd.depth??'—')+' / sel '+(dd.seldepth??'—'));
    row('nodes',fmtInt(dd.nodes));
    row('nps',fmtInt(dd.nps));
    row('time / move',dd.time_ms!=null?(dd.time_ms/1000).toFixed(1)+' s':(last?(last.think_ms/1000).toFixed(1)+' s':'—'));
    row('hashfull',dd.hashfull!=null?(dd.hashfull>100?(dd.hashfull/10)+'%':dd.hashfull+'%'):'—');
  }
  const em=moves.filter(m=>m.engine===key);
  if(em.length){row('avg think',(em.reduce((a,m)=>a+m.think_ms,0)/em.length/1000).toFixed(1)+' s/move');
    row('total nodes',fmtInt(em.reduce((a,m)=>a+(m.info?m.info.nodes||0:0),0)));}
  // Lily-only search internals go in their own block below the shared
  // rows, so depth/nodes/nps/time/hashfull/avg/total sit on identical
  // rows in both cards and the two engines can be compared at a glance.
  let lilyExtra='';
  if(key==='lily'){
    const exRows=[];
    const erow=(k,v)=>{if(v!=null&&v!=='')exRows.push(`<dt>${k}</dt><dd>${v}</dd>`)};
    erow('sims (root visits)',ex.lily_sims!=null?fmtInt(ex.lily_sims):null);erow('tree arena',ex.lily_tree!=null?fmtInt(ex.lily_tree):null);erow('cache hits',ex.lily_hits!=null?fmtInt(ex.lily_hits):null);erow('Q (win prob)',ex.lily_q!=null?ex.lily_q.toFixed(3):null);
    if(exRows.length)lilyExtra=`<div class="pvlab" style="margin-top:12px">Lily search</div><dl class="stats" style="margin-top:4px">${exRows.join('')}</dl>`;
  }
  let cands='';
  if(key==='lily'&&last&&last.root_candidates&&last.root_candidates.length){
    const top=last.root_candidates.slice(0,6),mx=top[0].visits||1;
    cands='<div class="cands"><div style="color:var(--faint)">root candidates (last move):</div>'+
      top.map(c=>`<div class="row ${c.chosen?'chosen':''}"><span>${c.san}</span><span class="bar"><i style="transform:scaleX(${c.visits/mx})"></i></span><span>${fmtInt(c.visits)}v Q=${c.q.toFixed(2)} π=${c.prior.toFixed(2)}</span></div>`).join('')+'</div>';
  }
  const tmLabel=(S.settings&&S.settings.search_mode==='c')?((S.settings.clock_tm==='off')?' · classic TM':` · SmoothTM ${(S.settings.clock_tm||'smooth16').replace('smooth','').replace(/(\d)(\d)/,'$1.$2')}`):'';
  const sub=key==='lily'
    ? `LiNN · ${S.settings&&S.settings.search_mode==='d'?'Mode D':(S.settings&&S.settings.search_mode==='ab'?'AB':'Mode C')}${tmLabel} · nets/${(S.settings&&S.settings.lily_net)||'lily_v3.bin'} · ${((S.settings&&S.settings.lily_threads)||1)} thread${((S.settings&&S.settings.lily_threads)||1)>1?'s':''}`
    : `Stockfish NNUE · ${(S.settings&&S.settings.sf_threads)||1} thread${((S.settings&&S.settings.sf_threads)||1)>1?'s':''}`;
  const scoreLine=`<div class="score-line${d&&d.score_type==='mate'?' mate':''}"><span class="score-lab">Score (stm)</span>${d?scoreStr(d):'—'}</div>`;
  const engCol=key==='lily'?S.config.lily_color:(S.config.lily_color==='w'?'b':'w');
  return `<h2>${name} <span class="engcol">${engCol==='w'?'White':'Black'}</span> ${think?'<span class="thinking"><span class="tdot" aria-hidden="true"></span>thinking…</span>':''}</h2>
    <div class="sub">${sub}</div>
    ${scoreLine}
    <dl class="stats">${rows.join('')||'<dt>—</dt><dd>no info yet</dd>'}</dl>
    ${lilyExtra}
    ${d&&d.pv_san?`<div class="pv"><span class="pvlab">PV:</span> ${d.pv_san}</div>`:''}${cands}`;
}
function renderBoard(fen,lastUci){
  const b=$('board'); b.innerHTML='';
  const turnW=(fen.split(' ')[1]||'w')==='w';
  b.setAttribute('aria-label',`Chessboard${lastUci?', after '+lastUci:''}. ${turnW?'White':'Black'} to move.`);
  const rows=fen.split(' ')[0].split('/');
  const pos={};let rank=7;
  for(const r of rows){let f=0;for(const ch of r){if(/\d/.test(ch))f+=+ch;else{pos[f+','+rank]=ch;f++;}}rank--;}
  const [a,b2]=lastUci? [lastUci.slice(0,2),lastUci.slice(2,4)]:[null,null];
  const orient=S.config.lily_color; // Lily at bottom
  const ranks=orient==='w'?[7,6,5,4,3,2,1,0]:[0,1,2,3,4,5,6,7];
  const files=orient==='w'?[0,1,2,3,4,5,6,7]:[7,6,5,4,3,2,1,0];
  for(const r of ranks)for(const f of files){
    const d=document.createElement('div');
    d.className='sq '+(((f+r)%2===0)?'l':'d');
    const sq='abcdefgh'[f]+(r+1); if(sq===a||sq===b2)d.classList.add('last');
    const p=pos[f+','+r];
    const turn=S.turn||'w';
    if(p){const col=p===p.toUpperCase()?'w':'b';const g=document.createElement('span');g.className='P-'+col;g.textContent=GLYPH[col][p.toLowerCase()];d.appendChild(g);
      if(p.toLowerCase()==='k'&&col===turn&&S.status==='playing')d.classList.add('check');}
    if(f===files[0]){const c=document.createElement('span');c.className='coord';c.style.left='2px';c.style.top='1px';c.textContent=r+1;d.appendChild(c);}
    if(r===ranks[7]){const c=document.createElement('span');c.className='coord';c.style.right='2px';c.style.bottom='1px';c.textContent='abcdefgh'[f];d.appendChild(c);}
    b.appendChild(d);
  }
}
function renderGraph(){
  const g=$('graph');
  const zero='<line x1="0" y1="45" x2="600" y2="45" stroke="currentColor" opacity=".18" style="color:var(--ink)"/>';
  if(S.moves.length<2){
    g.innerHTML=zero;
    g.setAttribute('aria-label',S.moves.length?'Evaluation graph, 1 move played.':'Evaluation graph, no moves yet.');
    return;
  }
  const pts=S.moves.map(m=>{const e=whiteEvalOf(m);let v=0;if(e)v=e.mate!=null?Math.sign(e.mate)*1500:e.cp;return Math.max(-1000,Math.min(1000,v));});
  const mx=pts.length, xOf=i=>(i/(mx-1)*596+2), yOf=v=>(45-v/1000*42);
  const path=pts.map((v,i)=>`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
  // Marker at the displayed ply (inspected move, else the live end).
  const di=viewPly!=null?viewPly:mx-1;
  const marker=`<line x1="${xOf(di).toFixed(1)}" y1="3" x2="${xOf(di).toFixed(1)}" y2="87" stroke="currentColor" stroke-width="1" stroke-dasharray="3 3" opacity=".55" style="color:var(--gold)"/><circle cx="${xOf(di).toFixed(1)}" cy="${yOf(pts[di]).toFixed(1)}" r="3.2" fill="currentColor" stroke="var(--bg)" stroke-width="1" style="color:var(--gold)"/>`;
  g.innerHTML=zero+`<polyline fill="none" stroke="currentColor" stroke-width="1.8" points="${path}"/>`+marker;
  const now=whiteEvalOf(S.moves[di]);
  g.setAttribute('aria-label',`Evaluation graph over ${mx} moves (White perspective). ${viewPly!=null?`Viewing ply ${di+1}, ${now?fmtEvalWhite(now)+' for White':'no score'}.`:`Current eval ${now?fmtEvalWhite(now)+' for White':'unavailable'}.`}`);
}
function hideResultToast(rb){
  if(!rb||rb.style.display==='none'||rb.classList.contains('is-hiding'))return;
  const done=()=>{rb.style.display='none';rb.classList.remove('is-hiding');rb.innerHTML='';if(resultHideTimer){clearTimeout(resultHideTimer);resultHideTimer=null;}};
  if(matchMedia('(prefers-reduced-motion: reduce)').matches){done();return;}
  rb.classList.add('is-hiding');
  resultHideTimer=setTimeout(done,150);
}
function resultHTML(){
  const main=`${esc(S.result||'')} ${esc(S.termination||'')}`.trim()||'Game finished';
  const pgn=S.pgn_path?`<span class="pgnline"><span>PGN saved</span><span class="pgnpath" title="${esc(S.pgn_path)}">${esc(midTrunc(S.pgn_path))}</span><button class="copybtn" id="copypath" type="button">Copy path</button></span>`:'';
  return `<span class="result-main">${main}</span>${pgn}<button class="toastclose" id="resultclose" type="button" aria-label="Dismiss result"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M18 6 6 18M6 6l12 12"/></svg></button>`;
}
document.addEventListener('click',e=>{
  if(e.target.closest('#resultclose')){hideResultToast($('resultbar'));return;}
  const cp=e.target.closest('#copypath');
  if(cp){
    const p=S&&S.pgn_path?S.pgn_path:'';
    const done=()=>{cp.textContent='Copied';setTimeout(()=>{if(cp.isConnected)cp.textContent='Copy path';},1600);};
    if(navigator.clipboard&&navigator.clipboard.writeText)navigator.clipboard.writeText(p).then(done,()=>{cp.textContent='Copy failed';});
    else cp.textContent='Copy failed';
  }
});
function render(){
  if(!S)return;
  // Status word only — the thinking side is already marked on its player
  // bar and engine card; stating it a third time in the header is duplicate.
  $('statuspill').textContent=offline?'no connection':S.status;
  $('statuspill').className='pill'+(S.status==='playing'&&!offline?' on':'')+(offline?' off':'');
  $('clockpill').textContent=`${S.config.clock_sec/60}+${S.config.inc_sec} · Lily ${S.config.lily_color==='w'?'White':'Black'}`;
  $('startbtn').disabled=S.status==='playing';
  $('stopbtn').disabled=S.status!=='playing';
  $('livebtn').disabled=viewPly==null;
  const rb=$('resultbar');
  if(S.result||S.status==='finished'||S.status==='aborted'||S.status==='error'){
    const key=[S.status,S.result,S.termination,S.pgn_path].join('|');
    if(key!==resultKey){
      resultKey=key;
      if(resultHideTimer){clearTimeout(resultHideTimer);resultHideTimer=null;}
      rb.classList.remove('is-hiding');
      rb.innerHTML=resultHTML();
      rb.style.display='block';
    }
  }else{
    resultKey=null;
    hideResultToast(rb);
  }
  const whiteIsLily=S.config.lily_color==='w';
  $('whowho').textContent=(whiteIsLily?'White · Lily':'White · Stockfish');
  $('bhwho').textContent=(whiteIsLily?'Black · Stockfish':'Black · Lily');
  // Player bars hug the board edges (standard GUI layout): top bar shows the
  // color at the top, bottom bar Lily's color; flex order flips with orientation.
  const topBar=whiteIsLily?$('clockb'):$('clockw'), botBar=whiteIsLily?$('clockw'):$('clockb');
  topBar.style.order=1; $('boardwrap').style.order=2; $('viewbar').style.order=3; botBar.style.order=4;
  $('matline').style.order=5; $('graphcard').style.order=6;
  document.querySelector('.boardcol').classList.toggle('inspecting',viewPly!=null);
  document.querySelector('.movescard').classList.toggle('empty',S.moves.length===0);
  let lastUci=null,fen=S.fen;
  if(viewPly!=null){const m=S.moves[viewPly];if(m){fen=m.fen_after;lastUci=m.uci;}}
  else if(S.moves.length)lastUci=S.moves[S.moves.length-1].uci;
  renderBoard(fen,lastUci);
  // Eval bar + number follow the displayed position: in inspection that
  // is the inspected ply's score, not the live one the paused board
  // would otherwise contradict.
  const dispMove=viewPly!=null?S.moves[viewPly]:null;
  const dispEval=dispMove?whiteEvalOf(dispMove):(S.last_score_mate!=null?{mate:S.last_score_mate}:S.last_score_white_cp!=null?{cp:S.last_score_white_cp}:null);
  const cp=dispEval?(dispEval.mate!=null?Math.sign(dispEval.mate)*1000:dispEval.cp):0;
  const frac=50+50*Math.tanh(cp/600)/Math.tanh(1000/600)*0.92;
  $('evalfill').style.transform=`scaleY(${Math.max(2,Math.min(98,frac))/100})`;
  $('evalfill').parentElement.title='Eval (White): '+(dispEval?(dispEval.mate!=null?('mate '+dispEval.mate):dispEval.cp+' cp'):'—');
  const showEval=dispEval&&(dispMove||S.moves.length>0||S.live.lily||S.live.stockfish);
  $('evalnum').textContent=showEval?fmtEvalWhite(dispEval)+' for White':'—';
  // Viewbar strip: last move when live, inspected-ply state when not.
  const vb=$('viewbar'), inspecting=viewPly!=null;
  vb.classList.toggle('inspecting',inspecting);
  $('viewlive').hidden=!inspecting;
  $('prevbtn').disabled=!S.moves.length||(viewPly===0);
  $('nextbtn').disabled=!S.moves.length||viewPly==null||viewPly>=S.moves.length-1;
  if(inspecting&&dispMove){
    $('viewtext').textContent=`Viewing ply ${dispMove.ply} · ${dispMove.san} by ${dispMove.engine} — clocks show the live game`;
  }else if(S.moves.length){
    const lm=S.moves[S.moves.length-1];
    $('viewtext').textContent=`Live · last: ${lm.san} by ${lm.engine} · ${(lm.think_ms/1000).toFixed(1)}s`;
  }else{
    $('viewtext').textContent=S.status==='playing'?'Live':'No moves yet';
  }
  renderSettings();
  const mat=materialOf(fen);
  $('matline').textContent='Material: '+(mat===0?'level':(mat>0?'+':'')+mat+' pawn units (White)')+' · halfmove clock '+((fen.split(' ')[4])??'—');
  $('card-lily').innerHTML=engineCard('lily',S.lily_name,S.live.lily,S.moves);
  $('card-stockfish').innerHTML=engineCard('stockfish',S.sf_name,S.live.stockfish,S.moves);
  const tb=$('movebody');
  const focusPly=document.activeElement&&document.activeElement.dataset?document.activeElement.dataset.ply:null;
  tb.innerHTML=S.moves.length?'':'<tr class="moves-empty"><td colspan="3">No moves yet — press <b>Start game</b> to begin.</td></tr>';
  for(let i=0;i<S.moves.length;i+=2){
    const tr=document.createElement('tr');
    const w=S.moves[i],bl=S.moves[i+1];
    tr.innerHTML=`<td class="n">${i/2+1}.</td>`;
    const sel=viewPly;
    const mk=(m,idx)=>{const td=document.createElement('td');td.className='mv'+(sel===idx?' sel':'');td.dataset.ply=idx;td.tabIndex=0;td.setAttribute('role','button');td.setAttribute('aria-label',`${m.san} by ${m.engine}, ${(m.think_ms/1000).toFixed(1)} seconds`);if(sel===idx)td.setAttribute('aria-current','true');td.innerHTML=m.san+`<br><span class="mvsub">${(m.think_ms/1000).toFixed(1)}s · clock ${fmtClock(+m.clock_after||0)}</span>`;td.title=`${m.engine} · ${m.uci} · ${(m.think_ms/1000).toFixed(1)}s`;const pick=()=>{viewPly=idx;render();};td.onclick=pick;td.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick();}};return td;};
    tr.appendChild(mk(w,i)); tr.appendChild(bl?mk(bl,i+1):document.createElement('td'));
    tb.appendChild(tr);
  }
  // Tbody is rebuilt every render; put keyboard focus back on its move cell.
  if(focusPly!=null){const fc=tb.querySelector(`td[data-ply="${focusPly}"]`);if(fc)fc.focus({preventScroll:true});}
  // Auto-scroll to the newest move when one is added (live view only, so
  // re-renders on every info line don't fight a user reading earlier moves).
  if(viewPly==null&&S.moves.length!==lastMovesLen){
    lastMovesLen=S.moves.length;
    const ms=document.querySelector('.moves-scroll');
    if(ms)ms.scrollTop=ms.scrollHeight;
  }
  if(viewPly!=null&&S.moves[viewPly]){
    const m=S.moves[viewPly],inf=m.info||{};
    $('movedetail').innerHTML=`<div class="pv">ply ${m.ply} · <b>${m.san}</b> (${m.uci}) by ${m.engine} · ${(m.think_ms/1000).toFixed(1)}s · clock left ${fmtClock(+m.clock_after||0)}`+
      (inf.score_val!=null?` · score ${scoreStr(inf)} (stm) · depth ${inf.depth??'—'} · nodes ${fmtInt(inf.nodes)}`:'')+
      (inf.pv_san?`<br>PV: ${inf.pv_san}`:'')+'</div>';
  }else $('movedetail').innerHTML='';
  renderGraph();
}
// Clock extrapolation anchor: set when the server clocks or the thinking
// side actually change, NOT on every snapshot. (Snapshots arrive per info
// line; resetting on each one froze the displayed clock during thinking
// and made it jump at move end, since the server deducts think time only
// when a move completes.)
function anchorState(){
  const tc=(S.status==='playing'&&S.thinking)
    ? (S.thinking==='lily'?S.config.lily_color:(S.config.lily_color==='w'?'b':'w'))
    : null;
  if(!anchor||anchor.w!==S.clocks.w||anchor.b!==S.clocks.b||anchor.tc!==tc){
    anchor={at:performance.now(),w:S.clocks.w,b:S.clocks.b,tc};
  }
}
function tickClocks(){
  if(!S||!anchor)return;
  const el=offline?0:(performance.now()-anchor.at)/1000;
  let w=anchor.w,b=anchor.b;
  if(anchor.tc==='w')w=Math.max(0,w-el);
  else if(anchor.tc==='b')b=Math.max(0,b-el);
  $('tw').textContent=fmtClock(w); $('tb').textContent=fmtClock(b);
  // No active ring while inspecting a past ply (the thinking side would
  // otherwise look like it's to move in the displayed position) or offline.
  const showActive=!offline&&viewPly==null;
  $('clockw').classList.toggle('active',showActive&&S.status==='playing'&&S.turn==='w');
  $('clockb').classList.toggle('active',showActive&&S.status==='playing'&&S.turn==='b');
  $('clockw').classList.toggle('low',w<30); $('clockb').classList.toggle('low',b<30);
  const ep=$('elapsedpill');
  if(ep&&S.started_at&&S.status==='playing'&&!offline)ep.textContent=fmtClock(Math.max(0,(Date.now()-Date.parse(S.started_at))/1000));
}
setInterval(tickClocks,100);
// ---- settings panel (applies on next Start) ----
let settingsDirty=false;
const SETNUM=['clock_min','inc_sec','d_nodes','lily_limit_value','sf_limit_value','sf_threads','sf_hash','opening_plies','opening_window_cp','max_plies'];
const SETSEL=['lily_color','lily_net','lily_threads','search_mode','recursive_mode','clock_tm','lily_limit_mode','sf_limit_mode'];
function renderSettings(){
  if(!S||!S.settings||settingsDirty)return;
  const st=S.settings;
  for(const k of SETNUM){const el=$('set_'+k);if(el)el.value=st[k]??'';}
  for(const k of SETSEL){const el=$('set_'+k);if(el)el.value=st[k]??'';}
  const sd=$('set_opening_seed');if(sd)sd.value=st.opening_seed??'';
}
const spanEl=document.getElementById('settingspanel');
if(spanEl){spanEl.addEventListener('input',()=>{settingsDirty=true;});spanEl.addEventListener('change',()=>{settingsDirty=true;});}
// Settings dropdown: gear button toggles; close / Esc / outside click closes.
// Opening animates from the gear (CSS origin-aware popover); closing plays
// the shorter exit along the same path, then hides. Esc/close return focus.
let settingsOpen=false,settingsCloseTimer=null;
function setSettingsOpen(open,returnFocus=false){
  if(!spanEl)return;
  const sb=$('settingsbtn');
  if(open){
    settingsOpen=true;
    if(settingsCloseTimer){clearTimeout(settingsCloseTimer);settingsCloseTimer=null;}
    spanEl.classList.remove('is-closing');
    spanEl.hidden=false;
    if(sb){sb.setAttribute('aria-expanded','true');sb.classList.add('on');}
  }else{
    if(!settingsOpen)return;
    settingsOpen=false;
    if(sb){sb.setAttribute('aria-expanded','false');sb.classList.remove('on');}
    spanEl.classList.add('is-closing');
    const wait=matchMedia('(prefers-reduced-motion: reduce)').matches?0:150;
    settingsCloseTimer=setTimeout(()=>{spanEl.hidden=true;spanEl.classList.remove('is-closing');settingsCloseTimer=null;},wait);
    if(returnFocus&&sb)sb.focus();
  }
}
const sbtn=$('settingsbtn');
if(sbtn)sbtn.onclick=e=>{e.stopPropagation();setSettingsOpen(!settingsOpen);};
const sclose=$('settingsclose');
if(sclose)sclose.onclick=e=>{e.stopPropagation();setSettingsOpen(false,true);};
document.addEventListener('click',e=>{if(settingsOpen&&spanEl&&!spanEl.contains(e.target))setSettingsOpen(false);});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&settingsOpen)setSettingsOpen(false,true);});
$('applysettings').onclick=async()=>{
  const btn=$('applysettings'),note=$('settingsnote');
  const st={};
  for(const k of SETNUM){const v=$('set_'+k).value;if(v!=='')st[k]=parseFloat(v);}
  for(const k of SETSEL)st[k]=$('set_'+k).value;
  const sv=$('set_opening_seed').value; st.opening_seed=sv===''?null:parseInt(sv,10);
  btn.disabled=true;btn.setAttribute('aria-busy','true');
  note.classList.remove('error');note.textContent='Saving…';
  try{
    const r=await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'settings',settings:st})});
    const j=await r.json().catch(()=>({}));
    if(j.ok&&r.ok){
      settingsDirty=false;
      note.textContent='Saved ✓ (applies on next Start).';
      if(S&&j.settings){S.settings=j.settings;renderSettings();}
    }else{
      note.classList.add('error');
      note.textContent='Rejected: '+(j.error||r.status)+' — previous settings kept. Try again.';
    }
  }catch(err){
    note.classList.add('error');
    note.textContent='Could not save settings (network error) — previous settings kept. Try again.';
  }finally{
    btn.disabled=false;btn.removeAttribute('aria-busy');
  }
};
$('startbtn').onclick=async()=>{viewPly=null;await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'start'})});};
$('stopbtn').onclick=async()=>{await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'stop'})});};
$('livebtn').onclick=()=>{viewPly=null;render();};
function stepView(dir){
  if(!S||!S.moves.length)return;
  if(viewPly==null){if(dir<0)viewPly=S.moves.length-1;else return;}
  else{
    viewPly+=dir;
    if(viewPly>=S.moves.length)viewPly=null; // stepping past the end returns to live
    if(viewPly<0)viewPly=0;
  }
  render();
  // Keep keyboard focus on the inspected move's cell after the rebuild.
  if(viewPly!=null){const c=document.querySelector(`#movebody td[data-ply="${viewPly}"]`);if(c)c.focus({preventScroll:true});}
}
$('prevbtn').onclick=()=>stepView(-1);
$('nextbtn').onclick=()=>stepView(1);
$('viewlive').onclick=()=>{viewPly=null;render();};
document.addEventListener('keydown',e=>{
  if(e.key!=='ArrowLeft'&&e.key!=='ArrowRight')return;
  if(settingsOpen)return;
  const t=e.target;
  if(t&&(t.tagName==='INPUT'||t.tagName==='SELECT'||t.tagName==='TEXTAREA'||t.isContentEditable))return;
  e.preventDefault();
  stepView(e.key==='ArrowLeft'?-1:1);
});
fetch('/state').then(r=>r.json()).then(s=>{S=s;anchorState();render();}).catch(()=>{offline=true;if(S)render();else{$('statuspill').textContent='no connection';$('statuspill').classList.add('off');}});
const es=new EventSource('/events');
es.onopen=()=>{if(offline){offline=false;if(S){anchorState();render();}}};
es.onerror=()=>{offline=true;if(S)render();else{$('statuspill').textContent='no connection';$('statuspill').classList.add('off');}};
es.onmessage=e=>{offline=false;S=JSON.parse(e.data);anchorState();if(viewPly!=null&&viewPly>=S.moves.length)viewPly=null;render();};
