(() => {
  'use strict';
  const { defineComponent, ref, reactive, computed, onMounted, onBeforeUnmount } = window.Vue;
  window.MultiStreamInference = defineComponent({
    name: 'MultiStreamInference',
    setup() {
      const sources = ref([]), limit = ref(1), serverActive = ref(0), scheduler = ref(null), error = ref('');
      const scenarios = ref(['knife', 'fight']);
      const describe = ref(true);
      const busy = ref(false);
      const slots = reactive(Array.from({ length: 3 }, (_, i) => ({ index: i + 1, sourceId: '', id: null, status: 'idle', previewing: false, videoEl: null, events: [], processed: 0, metrics: {}, fault: '' })));
      let alive = true;
      const active = computed(() => slots.filter(s => s.id).length);
      const sourceFor = id => sources.value.find(s => String(s.id) === String(id));
      const sourceName = id => sourceFor(id)?.name || '';
      const sourceIsFile = id => sourceFor(id)?.kind === 'file';
      const previewUrl = id => {
        const source = sourceFor(id);
        if (!source || !id) return '';
        if (source.kind === 'file') return `/uploads/${encodeURIComponent(String(source.uri).split(/[\\/]/).pop())}`;
        return `/api/sources/${encodeURIComponent(id)}/stream`;
      };
      const phase = status => ({ idle: '待机', starting: '启动中', connecting: '连接中', warming: '模型预热', running: '推理中', stopped: '已停止', ended: '已结束', error: '异常', disconnected: '连接断开' })[status] || status;
      async function api(path, options = {}) {
        const response = await fetch(path, { ...options, credentials: 'same-origin' });
        if (!response.ok) {
          let message; try { message = (await response.json()).detail; } catch { message = response.statusText; }
          throw new Error(typeof message === 'string' ? message : `请求失败（${response.status}）`);
        }
        return response.json();
      }
      async function refresh() {
        error.value = '';
        try {
          const [sourceData, streamData] = await Promise.all([api('/api/sources'), api('/api/streams')]);
          sources.value = (sourceData.items || []).filter(s => /^(https?|rtsp|rtmp|tcp|udp):/i.test(s.uri || '') || (s.kind === 'file' && !!s.uri));
          limit.value = Math.max(1, Number(streamData.max_streams) || 1); serverActive.value = (streamData.items || []).length; scheduler.value = streamData.scheduler || null;
          return true;
        } catch (e) { if (alive) error.value = e.message; return false; }
      }
      function updateEvent(slot, event) {
        if (!event || event.id == null) return;
        const i = slot.events.findIndex(item => String(item.id) === String(event.id));
        const previous = i >= 0 ? slot.events.splice(i, 1)[0] : {};
        slot.events.unshift({ ...previous, ...event });
        slot.events.splice(10);
      }
      function stop(slot, keepError = false) {
        const id = slot.id, socket = slot.socket;
        slot.id = null; slot.socket = null;
        if (socket) { socket.onopen = socket.onmessage = socket.onerror = socket.onclose = null; try { socket.close(); } catch {} }
        slot.previewing = false;
        if (slot.videoEl) { slot.videoEl.pause(); try { slot.videoEl.currentTime = 0; } catch {} slot.videoEl = null; }
        if (id) { serverActive.value = Math.max(0, serverActive.value - 1); api(`/api/streams/${encodeURIComponent(id)}`, { method: 'DELETE', keepalive: true }).catch(() => {}); }
        slot.status = keepError ? 'error' : 'stopped';
      }
      function receive(slot, sessionId, data) {
        if (!alive || slot.id !== sessionId) return;
        try {
          if (typeof data === 'string') {
            const message = JSON.parse(data);
            if (message.type === 'ready') { slot.status = 'warming'; if (sourceIsFile(slot.sourceId)) slot.videoEl?.play().catch(() => { slot.fault = '本地录像自动播放失败，请点击画面播放'; }); }
            else if (message.type === 'description') updateEvent(slot, message.event);
            else if (message.type === 'metrics') {
              if (!slot.socket || slot.socket.readyState !== WebSocket.OPEN) throw new Error('推理连接已断开');
              slot.socket.send(JSON.stringify({ type: 'result_received', seq: message.seq, epoch: message.epoch }));
              slot.status = 'running'; slot.processed = message.metrics?.processed || slot.processed + 1; slot.metrics = message.metrics || {};
            }
            else if (message.type === 'error') { slot.fault = typeof message.error === 'string' ? message.error : '推理服务返回错误'; stop(slot, true); }
            else if (message.type === 'status') slot.status = message.status === 'running' ? 'running' : (message.status || slot.status);
            else if (message.type === 'end') { slot.status = message.status === 'completed' ? 'ended' : 'error'; slot.id = null; slot.socket = null; serverActive.value = Math.max(0, serverActive.value - 1); }
            return;
          }
          if (!(data instanceof ArrayBuffer) || data.byteLength < 5) throw new Error('无效的推理结果帧');
          const size = new DataView(data).getUint32(0, false);
          if (!size || size > 1024 * 1024 || size + 4 >= data.byteLength) throw new Error('结果帧头无效');
          const header = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, size)));
          if (header.type !== 'frame' || String(header.session_id) !== String(sessionId)) throw new Error('结果帧与会话不匹配');
          if (!slot.socket || slot.socket.readyState !== WebSocket.OPEN) throw new Error('推理连接已断开');
          slot.socket.send(JSON.stringify({ type: 'result_received', seq: header.seq, epoch: header.epoch }));
          slot.status = 'running'; slot.processed = header.metrics?.processed || slot.processed + 1; slot.metrics = header.metrics || {};
        } catch (e) { slot.fault = e.message; stop(slot, true); }
      }
      async function start(slot) {
        if (!slot.sourceId || !scenarios.value.length || slot.id || busy.value) return;
        busy.value = true; slot.status = 'starting'; slot.fault = ''; slot.events = []; slot.processed = 0;
        if (slot.videoEl) { slot.videoEl.pause(); try { slot.videoEl.currentTime = 0; } catch {} slot.videoEl = null; }
        try {
          if (!await refresh()) throw new Error(error.value || '无法读取推理服务状态');
          if (serverActive.value >= limit.value) throw new Error(`推理服务最多支持 ${limit.value} 路，目前已有 ${serverActive.value} 路运行。`);
          const source = sourceFor(slot.sourceId);
          if (!source) throw new Error('请选择已登记的网络视频源');
          const created = await api('/api/streams', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: source.name || `通道 ${slot.index}`, source_id: source.id, scenarios: [...scenarios.value], describe: describe.value, send_frames: false }) });
          slot.id = created.id; slot.previewing = true; serverActive.value++;
          const url = new URL(created.ws_path, location.href);
          if (url.origin !== location.origin) throw new Error('拒绝连接非同源推理服务');
          url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
          const socket = new WebSocket(url); slot.socket = socket; socket.binaryType = 'arraybuffer'; slot.status = 'connecting';
          socket.onopen = () => { if (slot.id === created.id) slot.status = 'warming'; };
          socket.onmessage = event => receive(slot, created.id, event.data);
          socket.onerror = () => { if (slot.id === created.id) { slot.fault = 'WebSocket 连接异常'; stop(slot, true); } };
          socket.onclose = () => { if (slot.id === created.id) { slot.fault = '推理连接已断开'; stop(slot, true); } };
        } catch (e) { slot.fault = e.message; if (slot.id) stop(slot, true); else { slot.previewing = false; slot.status = 'error'; } }
        finally { busy.value = false; }
      }
      async function startSelected() {
        const chosen = slots.filter(slot => slot.sourceId && !slot.id);
        if (!chosen.length) return;
        if (!await refresh()) return;
        if (serverActive.value + chosen.length > limit.value) { error.value = `当前推理服务最多支持 ${limit.value} 路，同时运行数已达上限。`; return; }
        for (const slot of chosen) { if (!alive) break; await start(slot); }
      }
      function stopAll() { slots.forEach(slot => { if (slot.id) stop(slot); }); }
      onMounted(refresh);
      onBeforeUnmount(() => { alive = false; stopAll(); slots.forEach(slot => slot.videoEl?.pause()); });
      return { sources, slots, scenarios, describe, limit, serverActive, scheduler, error, active, busy, phase, refresh, start, startSelected, stop, stopAll, sourceName, sourceIsFile, previewUrl };
    },
    template: `
      <section class="multi-page">
        <header class="multi-heading"><div><div class="multi-kicker">EDGE VIDEO INFERENCE · MULTI CHANNEL</div><h1>多路视频推理</h1><p>选择已登记的网络摄像头或上传录像，同时运行多个推理通道。</p></div><div class="multi-capacity"><strong>{{ serverActive }} / {{ limit }}</strong><span>运行通道</span><button type="button" @click="refresh">刷新状态</button></div></header>
        <div class="multi-note"><b>推理能力说明</b><span>视频预览独立连续播放，检测结果帧只在后台处理，不会逐帧替换预览画面。当前检测模型为可见刀具、疑似打斗；通道上限由服务端 MAX_STREAMS 决定，输出仅作候选线索。</span></div>
        <section class="multi-panel"><div class="multi-panel-title"><div><h2>通道配置</h2><p>视频源来自「数据源管理」中已登记的网络流或上传录像；本地录像由服务端解码并逐帧推理。</p></div><div class="multi-panel-actions"><button type="button" @click="refresh">刷新数据源列表</button><button type="button" class="multi-primary" :disabled="busy || !slots.some(s => s.sourceId && !s.id)" @click="startSelected">启动已选择通道</button></div></div>
          <div class="multi-settings"><span>检测场景</span><label><input v-model="scenarios" type="checkbox" value="knife"> 可见刀具</label><label><input v-model="scenarios" type="checkbox" value="fight"> 疑似打斗</label><label class="multi-describe"><input v-model="describe" type="checkbox"> 生成事件解释</label></div>
          <div v-if="error" class="multi-error" role="alert">{{ error }}</div>
          <div class="multi-slots"><div v-for="slot in slots" :key="slot.index" class="multi-slot-config"><b>通道 {{ String(slot.index).padStart(2,'0') }}</b><select v-model="slot.sourceId" :disabled="!!slot.id"><option value="">选择「数据源管理」中的视频源</option><option v-for="source in sources" :key="source.id" :value="source.id">{{ source.name }} · {{ source.kind === 'file' ? '本地录像' : source.kind }}</option></select><button v-if="!slot.id" type="button" @click="start(slot)" :disabled="busy || !slot.sourceId || !scenarios.length">启动</button><button v-else type="button" class="multi-stop" @click="stop(slot)">停止</button></div></div>
          <p v-if="!sources.length" class="multi-empty">当前没有可用视频源。请先到「数据源管理」添加网络视频流或上传录像，再刷新列表。</p>
        </section>
        <div class="multi-wall-title"><h2>实时视频预览</h2><span>摄像头连续预览 · 本地录像原生播放 · 推理任务后台运行</span></div>
        <div class="multi-wall"><article v-for="slot in slots" :key="slot.index" class="multi-card"><header><div><b>{{ sourceName(slot.sourceId) || ('通道 ' + String(slot.index).padStart(2,'0')) }}</b><small>CH {{ String(slot.index).padStart(2,'0') }}</small></div><span class="multi-status" :data-status="slot.status">{{ phase(slot.status) }}</span></header><div class="multi-screen"><video v-if="slot.previewing && sourceIsFile(slot.sourceId)" :ref="el => slot.videoEl = el" :src="previewUrl(slot.sourceId)" controls muted playsinline preload="auto"></video><img v-else-if="slot.previewing" :src="previewUrl(slot.sourceId)" :alt="sourceName(slot.sourceId) + ' 实时预览'" /><div v-else><i>◉</i><b>{{ slot.sourceId ? '启动通道后播放视频' : '通道未选择视频源' }}</b><span>{{ slot.sourceId ? '视频预览与推理将在启动后同时开始' : '从数据源管理选择视频源' }}</span></div><span v-if="slot.id" class="multi-live">LIVE</span></div><footer><span>推理帧 <b>{{ slot.processed }}</b></span><span>处理速率 <b>{{ Number(slot.metrics.processing_fps || 0).toFixed(1) }} FPS</b></span><span>单帧 <b>{{ Math.round(slot.metrics.processing_ms || 0) }} ms</b></span></footer><p v-if="slot.fault" class="multi-error">{{ slot.fault }}</p><div class="multi-events"><div class="multi-events-head">候选事件 <span>{{ slot.events.length }}</span></div><div v-if="!slot.events.length" class="multi-no-event">暂无候选事件</div><div v-for="event in slot.events.slice(0,3)" :key="event.id" class="multi-event"><b>{{ event.kind === 'knife' ? '可见刀具候选' : event.kind === 'fight' ? '疑似打斗候选' : event.kind || '待复核候选' }}</b><p>{{ event.description || event.error || '事件已记录，等待人工复核' }}</p></div></div></article></div>
        <div v-if="scheduler" class="multi-runtime">GPU 调度状态：{{ JSON.stringify(scheduler) }}</div>
      </section>`
  });
})();
