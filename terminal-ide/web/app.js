'use strict';
const $ = id => document.getElementById(id);
const mobile = !!window.terminalMobile;
const token = mobile ? 'native-ssh' : location.hash.slice(1) || sessionStorage.getItem('ide-token');
if (token && !mobile) sessionStorage.setItem('ide-token', token);
history.replaceState(null, '', location.pathname);
let client = crypto.randomUUID(), connectionEpoch = 0;
let pendingInput = 0, editVersion = 0, openSequence = 0;
let generation, controller = false, documentState, originalText = '', dirty = false, paths = [], snapshotState, sending = Promise.resolve(), sizeKey = '', lost = false;
const message = text => { $('message').textContent = text; };
async function api(path, body) {
  const response = await fetch('/api/' + path, {method: body ? 'POST' : 'GET', headers: {'Authorization': 'Bearer ' + token, ...(body ? {'Content-Type':'application/json'} : {})}, body: body ? JSON.stringify(body) : undefined, cache:'no-store'});
  if (!response.ok) {
    if (mobile) { connectionEpoch++; controller = false; $('control').textContent = 'Observer'; }
    throw new Error(await response.text());
  }
  return response.json();
}
function action(body) {
  if (lost) return Promise.reject(new Error('Session lost. Reload to attach to the new shell; unsaved text remains here.'));
  return api('action', {generation, client, ...body});
}
function input(text) {
  if (!controller) return message('Take control before typing.');
  const bytes = Array.from(new TextEncoder().encode(text));
  if (bytes.length > 65536) return message('Paste exceeds the 64 KiB limit.');
  // At most one in-flight input request. Never retry after a network error.
  if (pendingInput >= 32) return message('Input backlog full; input was not sent.');
  const epoch = connectionEpoch;
  pendingInput++;
  sending = sending.then(() => { if (!controller || epoch !== connectionEpoch) throw new Error('Control lost; queued input discarded.'); return action({type:'input', bytes}); }).catch(e => { connectionEpoch++; controller = false; message('Input delivery uncertain or rejected. No retry: ' + e.message); }).finally(() => pendingInput--);
}
async function claim(takeover = false) {
  const epoch = connectionEpoch;
  try { await action({type:'claim', takeover}); if(epoch !== connectionEpoch) return; controller = true; $('control').textContent = 'You control this terminal'; sizeKey = ''; }
  catch(e) { connectionEpoch++; controller = false; $('control').textContent = 'Observer'; message(e.message); }
}
function draw(t) {
  snapshotState = t;
  const canvas = $('terminal'), ctx = canvas.getContext('2d'), ratio = devicePixelRatio || 1;
  const width = t.cols * 8.4, height = t.rows * 18;
  canvas.width = Math.ceil(width * ratio); canvas.height = height * ratio; canvas.style.width = width + 'px'; canvas.style.height = height + 'px';
  ctx.scale(ratio, ratio); ctx.textBaseline = 'top';
  for (let r=0; r<t.rows; r++) for (let c=0; c<t.cols; c++) { const cell=t.cells[r][c]; ctx.fillStyle=cell.bg; ctx.fillRect(c*8.4,r*18,8.5,18); }
  for (let r=0; r<t.rows; r++) for (let c=0; c<t.cols; c++) {
    const cell=t.cells[r][c]; if (cell.spacer) continue;
    ctx.fillStyle=cell.fg; ctx.font=(cell.bold?'bold ':'')+'14px monospace'; ctx.fillText(cell.text,c*8.4,r*18+1,cell.wide?16.8:8.4);
  }
  if(t.show_cursor && !t.exit) {ctx.strokeStyle='#d8e0ea';ctx.strokeRect(t.cursor[1]*8.4,t.cursor[0]*18,8.4,18);}
  $('terminal-text').textContent = t.cells.map(row => row.filter(c=>!c.spacer).map(c=>c.text).join('')).join('\n');
}
async function poll() {
  if (mobile && !window.mobileConnected) { setTimeout(poll, 200); return; }
  const epoch = connectionEpoch;
  try {
    const result = await api('snapshot');
    if (epoch !== connectionEpoch) { setTimeout(poll, 200); return; }
    if (generation && result.generation !== generation) { lost = true; controller = false; throw new Error('Daemon restarted. Session lost; reload to attach. Unsaved buffer retained.'); }
    const first = !generation; generation = result.generation;
    $('workspace').textContent = result.workspace; $('connection').textContent = result.terminal.exit ? 'Shell exited · '+result.terminal.exit : 'Connected';
    document.querySelector('.badge').textContent = result.workspace_kind === 'remote' ? 'Remote workspace' : 'Local host session';
    updateSync(result);
    draw(result.terminal);
    window.dispatchEvent(new CustomEvent('ide-snapshot', {detail: result}));
    if (result.terminal.io_error) message('PTY error: ' + result.terminal.io_error);
    if (first) { if (!mobile) await claim(); await refresh(); message(mobile ? 'Read-only. Take control when ready.' : 'Ready. Open a file or click the terminal to type.'); }
    if (controller && !result.terminal.exit) {
      const wrap=$('terminal-wrap'); if (wrap.hidden || (mobile && wrap.offsetParent === null)) { setTimeout(poll, 200); return; } const cols=Math.min(240,Math.max(2,Math.floor((wrap.clientWidth-12)/8.4))), rows=Math.min(100,Math.max(1,Math.floor((wrap.clientHeight-12)/18)));
      const key=rows+':'+cols;
      if(key!==sizeKey) {await action({type:'resize',rows,cols});sizeKey=key;}
    }
  } catch(e) { connectionEpoch++; controller = false; $('control').textContent='Observer'; $('connection').textContent='Disconnected'; message(e.message); window.dispatchEvent(new CustomEvent('ide-disconnected', {detail: e.message})); }
  setTimeout(poll, 200);
}
function renderFiles() {
  $('files').replaceChildren(); const filter=$('filter').value.toLowerCase();
  for(const path of paths.filter(p=>p.toLowerCase().includes(filter))) {
    const b=document.createElement('button');b.textContent=path;b.title=path;b.onclick=()=>openFile(path);$('files').append(b);
  }
}
async function refresh() {try {const result=await api('files');paths=result.files;renderFiles();$('file-note').textContent=`${paths.length} files${result.truncated?' · scan limit reached':''}${result.skipped_errors?' · unreadable entries: '+result.skipped_errors:''}`;} catch(e){message(e.message);} }
async function openFile(path) {
  if(dirty && !confirm('Discard unsaved changes in the current buffer?')) return;
  const opening=++openSequence, version=editVersion;
  try {const opened=await api('file?path='+encodeURIComponent(path));if(opening!==openSequence)return;if(version!==editVersion)return message('Open cancelled: your buffer changed while the file was loading.');documentState=opened;originalText=documentState.text;$('editor').value=originalText;$('editor').disabled=false;$('path').textContent=path;dirty=false;$('dirty').textContent='';$('save').disabled=true;message('Opened '+path);} catch(e){message(e.message);}
}
async function save() {
  if(!documentState || !dirty) return;
  const savingDocument = documentState;
  const text=$('editor').value;
  const crlf=originalText.includes('\r\n');
  if(originalText.replaceAll('\r\n','').includes('\r') || (crlf && originalText.replaceAll('\r\n','').includes('\n'))) return message('Mixed newline file: saving is disabled to preserve its exact bytes.');
  const savedText=crlf?text.replaceAll('\n','\r\n'):text;
  try {const result=await action({type:'save',document:{...savingDocument,text:savedText}});if(documentState !== savingDocument) return;documentState=result;originalText=result.text;dirty=$('editor').value!==text;$('dirty').textContent=dirty?'Unsaved':'';$('save').disabled=!dirty;message('Saved '+result.path);} catch(e){message(e.message+' · Your editor buffer is retained.');}
}
$('editor').addEventListener('input',()=>{editVersion++;dirty=true;$('dirty').textContent='Unsaved';$('save').disabled=false;});
$('editor').addEventListener('keydown',e=>{if($('editor').tagName==='TEXTAREA' && e.key==='Tab'){e.preventDefault();const t=e.target;t.setRangeText('    ',t.selectionStart,t.selectionEnd,'end');t.dispatchEvent(new Event('input'));}});
window.addEventListener('keydown',e=>{if((e.ctrlKey||e.metaKey)&&e.key==='s'){e.preventDefault();save();}});
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
$('filter').oninput=renderFiles;$('refresh').onclick=refresh;$('save').onclick=save;$('claim').onclick=()=>claim(true);
$('interrupt').onclick=()=>input('\x03');
$('terminate').onclick=async()=>{if(confirm('Terminate this shell? Background jobs may need separate cleanup.'))try{await action({type:'terminate'});message('Termination requested.');}catch(e){message(e.message);}};
$('terminal').addEventListener('keydown',e=>{
  if ($('terminal').dataset.readOnly === 'true') return;
  if(e.metaKey || (e.ctrlKey&&e.shiftKey)) return;
  const app=snapshotState?.app_cursor?'O':'[';
  const keys={Enter:'\r',Backspace:'\x7f',Tab:'\t',Escape:'\x1b',ArrowUp:'\x1b'+app+'A',ArrowDown:'\x1b'+app+'B',ArrowRight:'\x1b'+app+'C',ArrowLeft:'\x1b'+app+'D',Home:'\x1b'+app+'H',End:'\x1b'+app+'F',Delete:'\x1b[3~',PageUp:'\x1b[5~',PageDown:'\x1b[6~'};
  let text=keys[e.key];
  if(e.ctrlKey && e.key.length===1) {const code=e.key.toUpperCase().charCodeAt(0);if(code>=64&&code<=95)text=String.fromCharCode(code-64);}
  else if(!text && e.key.length===1)text=e.key;
  if(text!==undefined){e.preventDefault();input((e.altKey?'\x1b':'')+text);}
});
$('terminal').addEventListener('paste',e=>{if ($('terminal').dataset.readOnly === 'true') { e.preventDefault(); return; }e.preventDefault();let text=e.clipboardData.getData('text/plain');if(snapshotState?.bracketed_paste)text='\x1b[200~'+text.replaceAll('\x1b','')+'\x1b[201~';input(text);});
setInterval(()=>{if(controller&&!lost)claim();},5000);
if(!token)message('Open the full URL printed by the daemon to authenticate.');else poll();

let reviewedPatch = null, patchLoad = 0;
function clearPatch() {
  patchLoad++; reviewedPatch = null; $('patch-apply').disabled = true;
  $('patch-before').textContent = ''; $('patch-after').textContent = '';
  $('patch-path').textContent = ''; $('patch-file').value = '';
}
$('patch-file').onchange = async () => {
  const serial = ++patchLoad;
  reviewedPatch = null; $('patch-apply').disabled = true;
  try {
    const file = $('patch-file').files[0];
    if (!file || file.size > 2 * 1024 * 1024) throw new Error('Choose a patch smaller than 2 MiB.');
    const patch = JSON.parse(await file.text());
    const before = await api('file?path=' + encodeURIComponent(patch.path));
    const after = await api('patch/preview', patch);
    if (serial !== patchLoad) return;
    if (before.hash !== after.hash) throw new Error('File changed while loading the preview. Reopen the patch.');
    reviewedPatch = patch;
    $('patch-path').textContent = patch.path;
    $('patch-before').textContent = before.text; $('patch-after').textContent = after.text;
    $('patch-apply').disabled = false;
    message('Review the proposed changes, then apply when ready.');
  } catch (e) { if (serial === patchLoad) message(e.message); }
};
$('patch-dismiss').onclick = clearPatch;
$('patch-apply').onclick = async () => {
  if (!reviewedPatch) return;
  if (dirty) return message('Save your current buffer before applying a patch.');
  if (!controller) return message('Take control before applying a patch.');
  const patch = reviewedPatch;
  $('patch-apply').disabled = true;
  try {
    const result = await action({type: 'apply_patch', patch});
    // A user can type or switch files while the request is in flight.
    if (documentState?.path === result.path && !dirty) {
      documentState = result; originalText = result.text; $('editor').value = result.text;
      $('dirty').textContent = ''; $('save').disabled = true;
    }
    clearPatch(); message('Applied patch to ' + result.path);
  } catch (e) { message(e.message + ' · Reopen the patch to review again.'); reviewedPatch = null; }
};

// The desktop UI shares the lease and non-retrying action transport.
async function download(path, filename) {
  const response = await fetch('/api/' + path, {headers: {Authorization: 'Bearer ' + token}, cache:'no-store'});
  if (!response.ok) throw new Error(await response.text());
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement('a'); anchor.href = url; anchor.download = filename; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
window.ide = { api, action, download, getState: () => ({controller, lost, snapshot: snapshotState}), message, save };

let syncPending = false, completedSync = 0, syncError = '';
function updateSync(snapshot) {
  $('sync-panel').hidden = !snapshot.sync_available;
  const job = snapshot.sync;
  if (!job) return;
  $('sync-source').disabled = syncPending || job.running;
  $('sync-preview').disabled = $('sync-start').disabled = syncPending || job.running || !controller;
  $('sync-cancel').disabled = !job.running || !controller;
  if ($('sync-output').textContent !== job.output) $('sync-output').textContent = job.output;
  const status = syncError || (job.running ? `${job.preview ? 'Previewing' : 'Syncing'} ${job.source}…` : job.result || '');
  if ($('sync-status').textContent !== status) $('sync-status').textContent = status;
  if (job.id && !job.running && completedSync !== job.id) {
    completedSync = job.id;
    if (!job.preview) { refresh(); message('Sync finished. Reopen files to load remote changes; editor buffers were retained.'); }
  }
}
async function startSync(preview) {
  const source = $('sync-source').value.trim();
  if (!source) return message('Enter the absolute path to a local folder.');
  if (dirty) return message('Save or discard your editor changes before syncing.');
  if (!preview && !confirm('Copy this folder’s contents into the SSH workspace? Matching remote files may be overwritten.')) return;
  syncPending = true;
  syncError = '';
  $('sync-preview').disabled = $('sync-start').disabled = true;
  try { await action({type:'sync', source, preview}); }
  catch(e) { syncError = e.message + ' · Sync was not retried.'; message(syncError); }
  finally { syncPending = false; }
}
$('sync-preview').onclick = () => startSync(true);
$('sync-start').onclick = () => startSync(false);
$('sync-cancel').onclick = async () => {
  try { await action({type:'cancel_sync'}); } catch(e) { message(e.message); }
};

window.addEventListener('ide-snapshot', event => {
  const status = $('worker-status');
  if (!status) return;
  status.textContent = (event.detail.workers ?? []).map(w =>
    `${w.lane.toUpperCase()}: ${w.state} · ${w.completed} completed · ${w.failed} failed${w.error ? '\n' + w.error : ''}`
  ).join('\n');
});

// Native iPhone lifecycle: no capability in web storage, no automatic takeover.
if (mobile) {
  window.mobileConnection = connected => {
    connectionEpoch++; controller = false; client = crypto.randomUUID();
    window.mobileConnected = connected;
    $('control').textContent = 'Observer';
    if (connected) { generation = undefined; lost = false; }
    message(connected ? 'SSH connected. Take control explicitly.' : 'Disconnected. Input discarded; editor buffer retained.');
  };
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) window.mobileConnection(false);
  });
}
