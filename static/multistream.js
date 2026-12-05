(() => {
  'use strict';
  const { defineComponent, ref, reactive, computed, onMounted, onBeforeUnmount } = window.Vue;
  const STORAGE_KEY = 'traffic-multistream-runs-v1';
  const blankSlot = index => ({ index, sourceId: '', detTaskId: 'builtin9', runId: '', task: null, events: [], vlmLog: [], alerts: [], loading: false, error: '', previewError: '', videoEl: null });
  function readSavedSlots() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]');
      return Array.from({ length: 3 }, (_, index) => Object.assign(blankSlot(index + 1), saved[index] || {}));
    } catch { return Array.from({ length: 3 }, (_, index) => blankSlot(index + 1)); }
  }
  window.MultiStreamInference = defineComponent({
    name: 'MultiStreamInference',
    emits: ['open-run', 'open-view'],
    setup(_, { emit }) {
      const sources = ref([]), detTasks = ref([]), config = ref({}), error = ref(''), busy = ref(false), previewImage = ref('');
      const slots = reactive(readSavedSlots());
      const previewRefCallbacks = new WeakMap();
      const activeCount = computed(() => slots.filter(slot => ['pending', 'processing'].includes(slot.task?.status)).length);
      let alive = true, timer = null, polling = false;
      const sourceFor = id => sources.value.find(source => String(source.id) === String(id));
      const sourceVstStreamId = id => {
        const source = sourceFor(id);
        return source && String(source.kind || '').toLowerCase() === 'rtsp'
          ? window.VSTWebRTCPlayer.streamIdFromUri(source.uri) : '';
      };
      const taskFor = id => detTasks.value.find(task => task.id === id);
      const sourceName = id => sourceFor(id)?.name || '';
      const isFile = id => sourceFor(id)?.kind === 'file';
      const isActive = slot => ['pending', 'processing'].includes(slot.task?.status);
      const statusName = status => ({ pending: '排队中', processing: '分析中', completed: '已完成', failed: '异常结束', cancelled: '已取消', cancelling: '正在取消' })[status] || '未启动';
      const sourcePreview = id => {
        const source = sourceFor(id);
        if (!source || !id) return '';
        if (source.kind === 'file') {
          const uri = String(source.uri || '');
          const marker = '/uploads/';
          const at = uri.lastIndexOf(marker);
          const rel = at >= 0 ? uri.slice(at + marker.length) : uri.split(/[\\/]/).pop();
          return '/uploads/' + rel.split('/').map(encodeURIComponent).join('/');
        }
        return `/api/sources/${encodeURIComponent(id)}/video`;
      };
      function setPreviewVideo(slot, video) {
        if (slot.videoEl === video) return;
        if (slot.previewClient) {
          slot.previewClient.stop(true);
          slot.previewClient = null;
        }
        slot.videoEl = video;
        slot.previewStreamId = '';
        if (!video || !slot.runId) return;
        const streamId = sourceVstStreamId(slot.sourceId);
        if (!streamId) return;
        slot.previewStreamId = streamId;
        slot.previewClient = window.VSTWebRTCPlayer.create(video, streamId, (message, isError) => {
          if (isError) slot.previewError = message;
          else if (message === '连接中' || message === '在线' || message === '等待视频') slot.previewError = '';
        });
        slot.previewClient.start();
      }
      function previewRef(slot) {
        let callback = previewRefCallbacks.get(slot);
        if (!callback) {
          callback = video => setPreviewVideo(slot, video);
          previewRefCallbacks.set(slot, callback);
        }
        return callback;
      }
      function saveSlots() {
        try { localStorage.setItem(STORAGE_KEY, JSON.stringify(slots.map(slot => ({ sourceId: slot.sourceId, detTaskId: slot.detTaskId, runId: slot.runId })))); } catch {}
      }
      async function api(path, options = {}) {
        const response = await fetch(path, { ...options, credentials: 'same-origin' });
        if (!response.ok) {
          let message; try { message = (await response.json()).detail; } catch { message = response.statusText; }
          throw new Error(typeof message === 'string' ? message : `请求失败（${response.status}）`);
        }
        return response.json();
      }
      async function loadResources() {
        error.value = '';
        try {
          const [sourceData, taskData, runtime] = await Promise.all([api('/api/sources'), api('/api/det-tasks'), api('/api/config')]);
          sources.value = (sourceData.items || []).filter(source => /^(https?|rtsp|rtmp|tcp|udp):/i.test(source.uri || '') || (source.kind === 'file' && !!source.uri));
          detTasks.value = (taskData.items || []).filter(task => task.status === 'enabled');
          config.value = runtime || {};
          for (const slot of slots) {
            if (!taskFor(slot.detTaskId)) slot.detTaskId = taskFor(runtime.active_det_task)?.id || 'builtin9';
          }
          saveSlots();
          await pollSlots();
        } catch (e) { if (alive) error.value = e.message; }
      }
      async function loadSlot(slot) {
        if (!slot.runId) return;
        try {
          const detail = await api(`/api/tasks/${encodeURIComponent(slot.runId)}`);
          if (!alive || slot.runId !== detail.task?.id) return;
          slot.task = detail.task;
          slot.events = Array.isArray(detail.events) ? detail.events : [];
          slot.vlmLog = Array.isArray(detail.vlm_log) ? detail.vlm_log.slice().reverse() : [];
          const eventIds = new Set(slot.events.map(event => Number(event.id)));
          const sourceId = slot.task.source_id || slot.sourceId;
          const alertData = sourceId ? await api(`/api/alerts?source_id=${encodeURIComponent(sourceId)}&limit=200`) : { items: [] };
          if (alive && slot.runId === detail.task.id) slot.alerts = (alertData.items || []).filter(alert => eventIds.has(Number(alert.event_id)));
          slot.error = '';
        } catch (e) {
          if (!alive) return;
          if (/404|不存在/.test(e.message)) { slot.runId = ''; slot.task = null; slot.events = []; slot.vlmLog = []; slot.alerts = []; saveSlots(); }
          else slot.error = e.message;
        }
      }
      async function pollSlots() {
        if (polling || !alive) return;
        polling = true;
        try { await Promise.all(slots.filter(slot => slot.runId).map(loadSlot)); }
        finally { polling = false; }
      }
      function selectChanged() { saveSlots(); }
      async function start(slot, batch = false) {
        if (!slot.sourceId || !slot.detTaskId || slot.runId || slot.loading || (busy.value && !batch)) return;
        const source = sourceFor(slot.sourceId);
        if (!source) { slot.error = '请选择「数据源管理」中已登记的视频源'; return; }
        slot.loading = true; slot.error = ''; slot.previewError = ''; slot.task = null; slot.events = []; slot.vlmLog = []; slot.alerts = [];
        try {
          const created = await api('/api/runs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source_id: source.id, det_task_id: slot.detTaskId }) });
          slot.runId = created.run_id;
          saveSlots();
          await loadSlot(slot);
        } catch (e) { slot.error = e.message; }
        finally { slot.loading = false; }
      }
      async function startSelected() {
        const selected = slots.filter(slot => slot.sourceId && !slot.runId);
        if (!selected.length) return;
        busy.value = true;
        try { for (const slot of selected) { if (!alive) break; await start(slot, true); } }
        finally { busy.value = false; }
      }
      async function cancel(slot) {
        if (!slot.runId || !isActive(slot)) return;
        try {
          await api(`/api/tasks/${encodeURIComponent(slot.runId)}/cancel`, { method: 'POST' });
          await loadSlot(slot);
        } catch (e) { slot.error = e.message; }
      }
      function clearSlot(slot) {
        if (isActive(slot)) return;
        if (slot.previewClient) { slot.previewClient.stop(true); slot.previewClient = null; }
        if (slot.videoEl) { slot.videoEl.pause(); slot.videoEl.srcObject = null; slot.videoEl = null; }
        slot.runId = ''; slot.task = null; slot.events = []; slot.vlmLog = []; slot.alerts = []; slot.error = ''; slot.previewError = '';
        saveSlots();
      }
      function onPreviewError(slot) { slot.previewError = '视频预览连接失败；请检查数据源连通性后重试。'; }
      function openRun(slot) { if (slot.runId) emit('open-run', slot.runId); }
      function openAlert() { emit('open-view', 'alerts'); }
      function openReview() { emit('open-view', 'review'); }
      function fmtTime(value) {
        const number = Number(value);
        if (!Number.isFinite(number)) return '—';
        const minutes = Math.floor(number / 60), seconds = (number % 60).toFixed(1).padStart(4, '0');
        return `${minutes}:${seconds}`;
      }
      function severityClass(level) { return level ? `sev-${level}` : ''; }
      function snapshotUrl(name) { return name ? `/snapshots/${encodeURIComponent(name)}` : ''; }
      function openSnapshot(name) { previewImage.value = snapshotUrl(name); }
      function closeSnapshot() { previewImage.value = ''; }
      function onPreviewKeydown(event) { if (event.key === 'Escape') closeSnapshot(); }
      onMounted(async () => { window.addEventListener('keydown', onPreviewKeydown); await loadResources(); timer = setInterval(pollSlots, 2500); });
      onBeforeUnmount(() => {
        alive = false;
        window.removeEventListener('keydown', onPreviewKeydown);
        if (timer) clearInterval(timer);
        slots.forEach(slot => {
          if (slot.previewClient) slot.previewClient.stop(true);
          slot.videoEl?.pause();
        });
      });
      return { sources, detTasks, config, slots, activeCount, busy, error, previewImage, sourceFor, taskFor, sourceName, isFile, isActive, statusName, sourcePreview, sourceVstStreamId, previewRef, selectChanged, loadResources, start, startSelected, cancel, clearSlot, openRun, openAlert, openReview, fmtTime, severityClass, snapshotUrl, openSnapshot, closeSnapshot, onPreviewError };
    },
    template: `
      <section class="multi-page">
        <header class="multi-heading"><div><div class="multi-kicker">MULTI SOURCE · SHARED RUN PIPELINE</div><h1>多路视频推理</h1><p>各通道通过「运行记录」同一任务接口执行，结果同步进入运行记录、事件复核和告警中心。</p></div><div class="multi-capacity"><strong>{{ activeCount }} / 3</strong><span>运行通道</span><button type="button" @click="loadResources">刷新数据源与任务</button></div></header>
        <div class="multi-note"><b>统一检测链路</b><span>各路都调用运行记录使用的同一任务执行器：按所选算法任务执行小模型筛查、大模型复判或场景描述，并按同一规则写入事件和告警。</span></div>
        <section class="multi-panel"><div class="multi-panel-title"><div><h2>通道配置</h2><p>视频源来自「数据源管理」；每路独立选择算法任务，可单独启动或停止。</p></div><div class="multi-panel-actions"><button type="button" @click="loadResources">刷新数据源</button><button type="button" class="multi-primary" :disabled="busy || !slots.some(s => s.sourceId && !s.runId)" @click="startSelected">启动已选择通道</button></div></div>
          <div v-if="error" class="multi-error" role="alert">{{ error }}</div>
          <div class="multi-slots"><div v-for="slot in slots" :key="slot.index" class="multi-slot-config"><b>通道 {{ String(slot.index).padStart(2,'0') }}</b><select v-model="slot.sourceId" :disabled="!!slot.runId" @change="selectChanged"><option value="">选择数据源</option><option v-for="source in sources" :key="source.id" :value="source.id">{{ source.name }} · {{ source.kind === 'file' ? '本地录像' : source.kind }}</option></select><select v-model="slot.detTaskId" :disabled="!!slot.runId" @change="selectChanged"><option v-for="task in detTasks" :key="task.id" :value="task.id">{{ task.name }}</option></select><button v-if="!slot.runId" type="button" @click="start(slot)" :disabled="busy || slot.loading || !slot.sourceId || !slot.detTaskId">启动</button><button v-else-if="isActive(slot)" type="button" class="multi-stop" @click="cancel(slot)">停止分析</button><button v-else type="button" @click="clearSlot(slot)">清除通道</button></div></div>
          <p v-if="!sources.length" class="multi-empty">没有可用视频源。请先到「数据源管理」添加网络流或上传录像，再刷新列表。</p>
          <p v-if="!detTasks.length" class="multi-empty">没有已启用的检测任务，请先到「智能体库」启用任务。</p>
        </section>
        <div class="multi-wall-title"><h2>多路运行状态</h2><span>运行中 {{ activeCount }} 路 · MAX_CONCURRENT_ANALYSIS={{ config.max_concurrent_analysis || 1 }}；网络流会持续占用并发槽位，槽位不足时其余通道排队</span></div>
        <div class="multi-wall"><article v-for="slot in slots" :key="slot.index" class="multi-card" :class="severityClass(slot.events[0]?.severity)">
          <header><div><b>{{ sourceName(slot.sourceId) || ('通道 ' + String(slot.index).padStart(2,'0')) }}</b><small>CH {{ String(slot.index).padStart(2,'0') }}</small></div><span class="multi-status" :data-status="slot.task?.status || (slot.loading ? 'pending' : 'idle')">{{ slot.loading ? '创建任务' : statusName(slot.task?.status) }}</span></header>
          <div class="multi-screen"><video v-if="slot.runId && sourceVstStreamId(slot.sourceId)" :key="'vst-' + slot.runId" :ref="previewRef(slot)" autoplay muted playsinline></video><video v-else-if="slot.runId" :key="'source-' + slot.runId" :ref="previewRef(slot)" :src="sourcePreview(slot.sourceId)" autoplay controls muted playsinline preload="auto" @error="onPreviewError(slot)" @playing="slot.previewError = ''"></video><div v-else><i>◉</i><b>{{ slot.sourceId ? '启动分析后播放视频' : '通道未选择数据源' }}</b><span>{{ slot.sourceId ? '视频预览与运行记录任务同步启动' : '从数据源管理选择视频源' }}</span></div><span v-if="isActive(slot)" class="multi-live">ANALYZING</span></div>
          <div v-if="slot.task" class="multi-run-meta"><span>运行任务 <code>{{ slot.runId }}</code></span><span>{{ taskFor(slot.detTaskId)?.name || slot.task.det_task_id }}</span><el-progress v-if="isFile(slot.sourceId) && slot.task.progress > 0" :percentage="slot.task.progress" :status="slot.task.status === 'completed' ? 'success' : undefined" :stroke-width="7" /></div>
          <div v-if="slot.task" class="multi-metrics"><div><b>{{ slot.task.sampled_frames || 0 }}</b><span>抽帧</span></div><div><b>{{ slot.task.edge_checked_frames ?? slot.task.yolo_checked_frames ?? 0 }}</b><span>小模型检查</span></div><div><b>{{ slot.task.vlm_checked_frames || 0 }}</b><span>大模型调用</span></div><div><b>{{ slot.events.length }}</b><span>事件</span></div><div><b>{{ slot.alerts.length }}</b><span>告警</span></div></div>
          <section v-if="slot.task && slot.task.det_task_id === 'safety-stream'" class="multi-stage"><div class="multi-stage-head"><b>场景描述</b><span :data-state="slot.task.scene_description_status || 'idle'">{{ slot.task.scene_description_status === 'ready' ? '已生成' : slot.task.scene_description_status === 'running' ? '分析中' : slot.task.scene_description_status === 'disabled' ? '未启用' : slot.task.scene_description_status === 'failed' ? '失败' : '等待结果' }}</span></div><p>{{ slot.task.scene_description || (slot.task.scene_description_status === 'disabled' ? '大模型未启用。' : slot.task.scene_description_status === 'failed' ? (slot.task.error || '场景描述失败') : '等待场景分析结果') }}</p></section>
          <section v-if="slot.task" class="multi-stage multi-vlm"><div class="multi-stage-head"><b>事件记录</b><span :data-state="slot.task.last_vlm_status || 'idle'">{{ slot.task.last_vlm_status === 'called' ? '已调用' : slot.task.last_vlm_status === 'error' ? '调用异常' : slot.task.last_vlm_status === 'disabled' ? '未启用' : slot.task.last_vlm_status === 'skipped' ? '本轮跳过' : '等待结果' }}</span></div><p>{{ slot.task.last_vlm_output || '暂无风险事件' }}</p><small v-if="slot.task.last_vlm_at">{{ slot.task.last_vlm_event_type }} · {{ slot.task.last_vlm_confidence || '—' }} · {{ slot.task.last_vlm_at }}</small></section>
          <section v-if="slot.events.length" class="multi-run-events"><div class="multi-events-head">事件与证据 <span>{{ slot.events.length }}</span></div><div v-for="event in slot.events.slice(-3).reverse()" :key="event.id" class="multi-run-event"><img v-if="event.snapshot_path" :src="snapshotUrl(event.snapshot_path)" :alt="event.event_type + ' 证据截图，点击查看大图'" title="点击查看大图" role="button" tabindex="0" loading="lazy" @click="openSnapshot(event.snapshot_path)" @keydown.enter="openSnapshot(event.snapshot_path)"><div><b>{{ event.event_type }} <em v-if="event.severity">{{ event.severity }}</em></b><small>{{ fmtTime(event.timestamp_sec) }} · 置信度 {{ event.confidence || '—' }}</small><p>{{ event.description || '暂无说明' }}</p></div></div></section>
          <section v-if="slot.alerts.length" class="multi-alerts"><div class="multi-events-head">已触发告警 <span>{{ slot.alerts.length }}</span></div><div v-for="alert in slot.alerts.slice(0,3)" :key="alert.id" class="multi-alert"><b>{{ alert.severity }} · {{ alert.event_type || alert.title }}</b><span>{{ alert.title }}</span></div></section>
          <p v-if="slot.error" class="multi-error">{{ slot.error }}</p>
          <p v-if="slot.previewError" class="multi-error">{{ slot.previewError }}</p>
          <footer v-if="slot.runId" class="multi-card-actions"><button type="button" @click="openRun(slot)">在运行记录查看完整详情</button><button type="button" @click="openReview">事件复核</button><button type="button" @click="openAlert">告警中心</button></footer>
        </article></div>
        <Teleport to="body"><div v-if="previewImage" class="multi-image-lightbox" role="dialog" aria-modal="true" aria-label="事件证据大图" @click.self="closeSnapshot"><button type="button" class="multi-image-close" aria-label="关闭大图" @click="closeSnapshot">×</button><img :src="previewImage" alt="事件证据大图" @click.stop></div></Teleport>
      </section>`
  });
})();
