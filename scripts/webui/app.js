// Stockfish vs Lily WebUI — served by scripts/stockfish_vs_lily.py (see index.html).
// Talks to the runner over SSE (/events), /state, and POST /control.
const $=id=>document.getElementById(id);
// Filled glyphs for both colors; .P-w/.P-b CSS color + shadow distinguish sides
// (outline glyphs ♔♙… wash out on light squares).
const GLYPH={w:{k:'♚',q:'♛',r:'♜',b:'♝',n:'♞',p:'♟'},b:{k:'♚',q:'♛',r:'♜',b:'♝',n:'♞',p:'♟'}};
let S=null, viewPly=null, anchor=null;
// Result banner auto-dismiss: shown for RESULT_HIDE_MS after a result appears,
// then hidden until the state key changes (new result / new game).
const RESULT_HIDE_MS=5000;
let resultKey=null, resultTimer=null, resultDismissed=null;
let lastMovesLen=-1; // for auto-scrolling the moves list on new moves (live view only)
const fmtClock=s=>{s=Math.max(0,s);const m=Math.floor(s/60),ss=s-m*60;return m+':'+ss.toFixed(1).padStart(4,'0')};
const fmtInt=n=>n==null?'—':Number(n).toLocaleString('en-US');
function materialOf(fen){const V={p:1,n:3,b:3,r:5,q:9};let s=0;for(const ch of (fen.split(' ')[0]||'')){const l=ch.toLowerCase();if(l in V)s+=(ch===l?-V[l]:V[l]);}return s;}
function scoreStr(i){if(!i||i.score_val==null)return'—';return i.score_type==='mate'?('mate '+i.score_val):(i.score_val>0?'+':'')+i.score_val+' cp';}
function engineCard(key,name,info,moves){
  const last=[...moves].reverse().find(m=>m.engine===key);
  const d=info||(last?last.info:null);
  const ex=d&&d.extras?d.extras:{};
  const think=S.thinking===key;
  const rows=[];
  const row=(k,v)=>{if(v!=null&&v!=='')rows.push(`<dt>${k}</dt><dd>${v}</dd>`)};
  row('score',d?scoreStr(d):null);
  row('depth',d?(d.depth??'—')+' / sel '+(d.seldepth??'—'):null);
  row('nodes',d?fmtInt(d.nodes):null);
  row('nps',d?fmtInt(d.nps):null);
  row('time / move',d&&d.time_ms!=null?(d.time_ms/1000).toFixed(1)+' s':(last?last.think_ms/1000+' s':null));
  if(key==='lily'){row('sims (root visits)',ex.lily_sims!=null?fmtInt(ex.lily_sims):null);row('tree arena',ex.lily_tree!=null?fmtInt(ex.lily_tree):null);row('cache hits',ex.lily_hits!=null?fmtInt(ex.lily_hits):null);row('Q (win prob)',ex.lily_q!=null?ex.lily_q.toFixed(3):null);}
  row('hashfull',d&&d.hashfull!=null?(d.hashfull>100?(d.hashfull/10)+'%':d.hashfull+'%'):null);
  const em=moves.filter(m=>m.engine===key);
  if(em.length){row('avg think',(em.reduce((a,m)=>a+m.think_ms,0)/em.length/1000).toFixed(1)+' s/move');
    row('total nodes',fmtInt(em.reduce((a,m)=>a+(m.info?m.info.nodes||0:0),0)));}
  let cands='';
  if(key==='lily'&&last&&last.root_candidates&&last.root_candidates.length){
    const top=last.root_candidates.slice(0,6),mx=top[0].visits||1;
    cands='<div class="cands"><div style="color:var(--dim)">root candidates (last move):</div>'+
      top.map(c=>`<div class="row ${c.chosen?'chosen':''}"><span>${c.san}</span><span class="bar"><i style="width:${100*c.visits/mx}%"></i></span><span>${fmtInt(c.visits)}v Q=${c.q.toFixed(2)} π=${c.prior.toFixed(2)}</span></div>`).join('')+'</div>';
  }
  const tmLabel=(S.settings&&S.settings.search_mode==='c')?((S.settings.clock_tm==='off')?' · classic TM':` · SmoothTM ${(S.settings.clock_tm||'smooth16').replace('smooth','').replace(/(\d)(\d)/,'$1.$2')}`):'';
  const sub=key==='lily'
    ? `LiNN · ${S.settings&&S.settings.search_mode==='d'?'Mode D':(S.settings&&S.settings.search_mode==='ab'?'AB':'Mode C')}${tmLabel} · nets/${(S.settings&&S.settings.lily_net)||'lily_v3.bin'} · ${((S.settings&&S.settings.lily_threads)||1)} thread${((S.settings&&S.settings.lily_threads)||1)>1?'s':''}`
    : `Stockfish NNUE · ${(S.settings&&S.settings.sf_threads)||1} thread${((S.settings&&S.settings.sf_threads)||1)>1?'s':''}`;
  return `<h2>${name} ${think?'<span class="thinking">● thinking…</span>':''}</h2>
    <div class="sub">${sub}</div>
    <dl class="stats">${rows.join('')||'<dt>—</dt><dd>no info yet</dd>'}</dl>
    ${d&&d.pv_san?`<div class="pv"><span style="color:var(--dim)">PV:</span> ${d.pv_san}</div>`:''}${cands}`;
}
function renderBoard(fen,lastUci){
  const b=$('board'); b.innerHTML='';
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
  const pts=S.moves.map((m,i)=>{let v=0;const inf=m.info;if(inf&&inf.score_val!=null){const s=inf.score_type==='mate'?Math.sign(inf.score_val)*1500:inf.score_val;v=(m.color==='w'?s:-s);}return[i+1,Math.max(-1000,Math.min(1000,v))];});
  const g=$('graph'); if(pts.length<2){g.innerHTML='<line x1="0" y1="45" x2="600" y2="45" stroke="#e06c6066"/>';return;}
  const mx=pts.length, path=pts.map((p,i)=>`${(i/(mx-1)*596+2).toFixed(1)},${(45-p[1]/1000*42).toFixed(1)}`).join(' ');
  const zero='<line x1="0" y1="45" x2="600" y2="45" stroke="#ffffff33"/>';
  g.innerHTML=zero+`<polyline fill="none" stroke="#7fb069" stroke-width="1.8" points="${path}"/>`;
}
function render(){
  if(!S)return;
  $('statuspill').textContent=S.status+(S.thinking?` — ${S.thinking} to move`:'');
  $('statuspill').className='pill'+(S.status==='playing'?' on':'');
  $('clockpill').textContent=`${S.config.clock_sec/60}+${S.config.inc_sec} · Lily ${S.config.lily_color==='w'?'White':'Black'}`;
  $('startbtn').disabled=S.status==='playing';
  $('stopbtn').disabled=S.status!=='playing';
  $('livebtn').disabled=viewPly==null;
  const rb=$('resultbar');
  if(S.result||S.status==='finished'||S.status==='aborted'||S.status==='error'){
    const key=[S.status,S.result,S.termination,S.pgn_path].join('|');
    if(key!==resultKey){resultKey=key;resultDismissed=null;if(resultTimer){clearTimeout(resultTimer);resultTimer=null;}}
    if(resultDismissed===key){
      rb.style.display='none';
    }else{
      rb.style.display='block';
      rb.textContent=`${S.result||''} ${S.termination||''}`.trim()+(S.pgn_path?` · PGN: ${S.pgn_path}`:'');
      if(!resultTimer)resultTimer=setTimeout(()=>{resultTimer=null;resultDismissed=resultKey;const el=$('resultbar');if(el)el.style.display='none';},RESULT_HIDE_MS);
    }
  }else{
    resultKey=null; resultDismissed=null;
    if(resultTimer){clearTimeout(resultTimer);resultTimer=null;}
    rb.style.display='none';
  }
  const whiteIsLily=S.config.lily_color==='w';
  $('whowho').textContent=(whiteIsLily?'White · Lily':'White · Stockfish');
  $('bhwho').textContent=(whiteIsLily?'Black · Stockfish':'Black · Lily');
  // Player bars hug the board edges (standard GUI layout): top bar shows the
  // color at the top, bottom bar Lily's color; flex order flips with orientation.
  const topBar=whiteIsLily?$('clockb'):$('clockw'), botBar=whiteIsLily?$('clockw'):$('clockb');
  topBar.style.order=1; $('boardwrap').style.order=2; botBar.style.order=3;
  $('matline').style.order=4; $('graphcard').style.order=5;
  let lastUci=null,fen=S.fen;
  if(viewPly!=null){const m=S.moves[viewPly];if(m){fen=m.fen_after;lastUci=m.uci;}}
  else if(S.moves.length)lastUci=S.moves[S.moves.length-1].uci;
  renderBoard(fen,lastUci);
  const cp=S.last_score_mate!=null?Math.sign(S.last_score_mate)*1000:S.last_score_white_cp||0;
  const frac=50+50*Math.tanh(cp/600)/Math.tanh(1000/600)*0.92;
  $('evalfill').style.height=Math.max(2,Math.min(98,frac))+'%';
  $('evalfill').parentElement.title='Eval (White): '+(S.last_score_mate!=null?('mate '+S.last_score_mate):cp+' cp');
  renderSettings();
  const mat=materialOf(fen);
  $('matline').textContent='Material: '+(mat===0?'level':(mat>0?'+':'')+mat+' pawn units (White)')+' · halfmove clock '+((fen.split(' ')[4])??'—');
  $('card-lily').innerHTML=engineCard('lily',S.lily_name,S.live.lily,S.moves);
  $('card-stockfish').innerHTML=engineCard('stockfish',S.sf_name,S.live.stockfish,S.moves);
  const tb=$('movebody');tb.innerHTML='';
  for(let i=0;i<S.moves.length;i+=2){
    const tr=document.createElement('tr');
    const w=S.moves[i],bl=S.moves[i+1];
    tr.innerHTML=`<td class="n">${i/2+1}.</td>`;
    const sel=viewPly;
    const mk=(m,idx)=>{const td=document.createElement('td');td.className='mv'+(sel===idx?' sel':'');td.innerHTML=m.san+`<br><span class="mvsub">${(m.think_ms/1000).toFixed(1)}s · ⏱${m.clock_after}s</span>`;td.title=`${m.engine} · ${m.uci} · ${(m.think_ms/1000).toFixed(1)}s`;td.onclick=()=>{viewPly=idx;render();};return td;};
    tr.appendChild(mk(w,i)); tr.appendChild(bl?mk(bl,i+1):document.createElement('td'));
    tb.appendChild(tr);
  }
  // Auto-scroll to the newest move when one is added (live view only, so
  // re-renders on every info line don't fight a user reading earlier moves).
  if(viewPly==null&&S.moves.length!==lastMovesLen){
    lastMovesLen=S.moves.length;
    const ms=document.querySelector('.moves-scroll');
    if(ms)ms.scrollTop=ms.scrollHeight;
  }
  if(viewPly!=null&&S.moves[viewPly]){
    const m=S.moves[viewPly],inf=m.info||{};
    $('movedetail').innerHTML=`<div class="pv">ply ${m.ply} · <b>${m.san}</b> (${m.uci}) by ${m.engine} · ${(m.think_ms/1000).toFixed(1)}s · clock left ${m.clock_after}s`+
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
  const el=(performance.now()-anchor.at)/1000;
  let w=anchor.w,b=anchor.b;
  if(anchor.tc==='w')w=Math.max(0,w-el);
  else if(anchor.tc==='b')b=Math.max(0,b-el);
  $('tw').textContent=fmtClock(w); $('tb').textContent=fmtClock(b);
  $('clockw').classList.toggle('active',S.status==='playing'&&S.turn==='w');
  $('clockb').classList.toggle('active',S.status==='playing'&&S.turn==='b');
  $('clockw').classList.toggle('low',w<30); $('clockb').classList.toggle('low',b<30);
  const ep=$('elapsedpill');
  if(ep&&S.started_at&&S.status==='playing')ep.textContent='⏱ '+fmtClock(Math.max(0,(Date.now()-Date.parse(S.started_at))/1000));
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
// Settings dropdown: gear button toggles; ✕ / Esc / outside click closes.
function setSettingsOpen(open){if(spanEl)spanEl.hidden=!open;const sb=$('settingsbtn');if(sb)sb.classList.toggle('on',open);}
const sbtn=$('settingsbtn');
if(sbtn)sbtn.onclick=e=>{e.stopPropagation();setSettingsOpen(spanEl.hidden);};
const sclose=$('settingsclose');
if(sclose)sclose.onclick=e=>{e.stopPropagation();setSettingsOpen(false);};
document.addEventListener('click',e=>{if(spanEl&&!spanEl.hidden&&!spanEl.contains(e.target))setSettingsOpen(false);});
document.addEventListener('keydown',e=>{if(e.key==='Escape')setSettingsOpen(false);});
$('applysettings').onclick=async()=>{
  const st={};
  for(const k of SETNUM){const v=$('set_'+k).value;if(v!=='')st[k]=parseFloat(v);}
  for(const k of SETSEL)st[k]=$('set_'+k).value;
  const sv=$('set_opening_seed').value; st.opening_seed=sv===''?null:parseInt(sv,10);
  const r=await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'settings',settings:st})});
  const j=await r.json().catch(()=>({}));
  settingsDirty=false;
  $('settingsnote').textContent=j.ok?'Saved ✓ (applies on next Start).':'Rejected: '+(j.error||r.status)+' — previous settings kept.';
  if(S&&j.settings){S.settings=j.settings;renderSettings();}
};
$('startbtn').onclick=async()=>{viewPly=null;await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'start'})});};
$('stopbtn').onclick=async()=>{await fetch('/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({action:'stop'})});};
$('livebtn').onclick=()=>{viewPly=null;render();};
fetch('/state').then(r=>r.json()).then(s=>{S=s;anchorState();render();});
const es=new EventSource('/events');
es.onmessage=e=>{S=JSON.parse(e.data);anchorState();if(viewPly!=null&&viewPly>=S.moves.length)viewPly=null;render();};
