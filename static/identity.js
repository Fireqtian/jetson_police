(() => {
  'use strict';
  const { defineComponent, ref, reactive, computed, onMounted, onBeforeUnmount } = Vue;
  window.IdentityAnalysis = defineComponent({
    name: 'IdentityAnalysis',
    setup() {
      const jobs = ref([]), selected = ref(null), selectedId = ref(''), file = ref(null), sourceTask = ref(null), loading = ref(false);
      const deletingId = ref('');
      const error = ref(''), capability = ref(null), uploadProgress = ref(0), video = ref(null), person = ref(null);
      const cleanupBusy = ref(false), cleanupForm = reactive({ min_observations: 5, excluded_ids: [] });
      const form = reactive({ tracking_model: 'legacy', reid_model: 'x1_0', describe: false, sample_fps: 8, refine_identity: false });
      const modelNames = { legacy: 'BoT-SORT + OSNet（原版）', fdta: 'FDTA', camel: 'CAMELTrack + KPR' };
      const modelName = job => modelNames[job?.options?.tracking_model || 'legacy'] || '未知模型';
      const canRun = computed(() => capability.value?.tracking_models?.[form.tracking_model]?.available &&
        (form.tracking_model !== 'legacy' || capability.value?.reid_available?.[form.reid_model]));
      const modelHint = computed(() => ({
        fdta: '按所选帧率分析录像。',
        camel: '按所选帧率分析录像。',
        legacy: '使用 OSNet 外观特征辅助人物跟踪。'
      })[form.tracking_model]);
      const stageNames = { uploading: '上传录像', queued: '排队等待', loading: '加载人物模型', reid: '提取清晰外观证据', refining: '复核人物身份', confirming: '确认人物身份', cleaning: '清理人物编号', tracking: '检测与初步跟踪', linking: '整理身份与时间线', rendering: '渲染最终编号', encoding: '生成结果视频', describing: '按人物生成行为解释', finalizing: '整理结果', completed: '已完成', cancelling: '正在取消', cancelled: '已取消', stopped: '已停止' };
      const statusNames = { pending: '排队中', uploading: '上传中', processing: '分析中', completed: '已完成', failed: '失败', cancelled: '已取消', cancelling: '取消中', interrupted: '服务中断' };
      const result = computed(() => selected.value?.result);
      const cleanupRemoved = computed(() => (result.value?.persons || []).filter(item => cleanupForm.excluded_ids.includes(item.id)).map(item => item.id));
      const cleanupValid = computed(() => Number.isInteger(cleanupForm.min_observations) && cleanupForm.min_observations >= 1 && cleanupForm.min_observations <= 10000);
      const active = computed(() => selected.value && ['pending', 'processing', 'cancelling'].includes(selected.value.status));
      const canDeleteJob = job => ['completed', 'cancelled', 'failed', 'interrupted'].includes(job.status);
      const url = name => `/api/identity/jobs/${encodeURIComponent(selectedId.value)}/files/${encodeURIComponent(name)}`;
      let alive = true, timer = null, xhr = null, controller = new AbortController(), polling = false, generation = 0;
      async function api(path, options = {}) {
        const response = await fetch(path, { ...options, credentials: 'same-origin', signal: controller.signal });
        if (!response.ok) {
          let message; try { message = (await response.json()).detail; } catch { message = response.statusText; }
          throw new Error(typeof message === 'string' ? message : `请求失败（${response.status}）`);
        }
        return response.json();
      }
      async function load() {
        if (polling || !alive) return;
        polling = true;
        try {
          const data = await api('/api/identity/jobs');
          if (alive) jobs.value = data.items;
          if (selectedId.value && !selected.value?.result) await select(selectedId.value, false);
        } catch (e) { if (alive && e.name !== 'AbortError') error.value = e.message; }
        finally { polling = false; }
      }
      async function select(id, reset = true) {
        const ticket = ++generation;
        selectedId.value = id;
        if (reset) {
          selected.value = null; person.value = null; error.value = '';
          cleanupForm.min_observations = 5; cleanupForm.excluded_ids = [];
        }
        try {
          const data = await api(`/api/identity/jobs/${encodeURIComponent(id)}`);
          if (!alive || ticket !== generation || selectedId.value !== id) return;
          selected.value = data;
          if (data.result && !person.value) person.value = data.result.persons[0] || null;
        } catch (e) { if (alive && ticket === generation && e.name !== 'AbortError') error.value = e.message; }
      }
      function choose(event) { file.value = event.target.files[0] || null; sourceTask.value = null; error.value = ''; }
      async function start() {
        if ((!file.value && !sourceTask.value) || loading.value || !canRun.value) return;
        error.value = '';
        if (file.value && file.value.size > capability.value.max_upload_mb * 1024 * 1024) { error.value = '录像超过上传大小限制'; return; }
        loading.value = true; uploadProgress.value = 0;
        const body = new FormData();
        if (sourceTask.value) body.append('source_task_id', sourceTask.value.id);
        else body.append('file', file.value);
        Object.entries(form).forEach(([key, value]) => body.append(key, String(key === 'refine_identity' && form.tracking_model === 'legacy' ? false : value)));
        try {
          const data = await new Promise((resolve, reject) => {
            xhr = new XMLHttpRequest(); xhr.open('POST', '/api/identity/jobs'); xhr.responseType = 'json';
            xhr.upload.onprogress = e => { if (alive && e.lengthComputable) uploadProgress.value = Math.round(e.loaded / e.total * 100); };
            xhr.onload = () => xhr.status >= 200 && xhr.status < 300 ? resolve(xhr.response) : reject(new Error(xhr.response?.detail || `上传失败（${xhr.status}）`));
            xhr.onerror = () => reject(new Error('录像上传连接失败'));
            xhr.onabort = () => reject(new Error('已取消上传'));
            xhr.send(body);
          });
          if (alive) { sourceTask.value = null; await select(data.id); await load(); }
        } catch (e) { if (alive) error.value = e.message; }
        finally { if (alive) loading.value = false; xhr = null; }
      }
      async function cancel() {
        try { await api(`/api/identity/jobs/${selectedId.value}/cancel`, { method: 'POST' }); await select(selectedId.value, false); }
        catch (e) { if (alive) error.value = e.message; }
      }
      async function deleteJob(job) {
        if (!canDeleteJob(job) || deletingId.value) return;
        try { await ElementPlus.ElMessageBox.confirm(`删除分析记录“${job.filename}”及其结果文件？`, '确认删除', { type: 'warning' }); }
        catch { return; }
        deletingId.value = job.id;
        try {
          await api(`/api/identity/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' });
          if (selectedId.value === job.id) { generation++; selectedId.value = ''; selected.value = null; person.value = null; }
          await load();
          ElementPlus.ElMessage.success('分析记录已删除');
        } catch (e) { if (alive) error.value = e.message; }
        finally { if (alive) deletingId.value = ''; }
      }
      async function cleanResult() {
        if (cleanupBusy.value || !cleanupRemoved.value.length) return;
        cleanupBusy.value = true; error.value = '';
        const parent = selectedId.value;
        try {
          const data = await api(`/api/identity/jobs/${encodeURIComponent(parent)}/clean`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ min_observations: 1, excluded_ids: cleanupForm.excluded_ids })
          });
          if (alive && selectedId.value === parent) await select(data.id);
          await load();
        } catch (e) { if (alive && e.name !== 'AbortError') error.value = e.message; }
        finally { if (alive) cleanupBusy.value = false; }
      }
      function selectShort() {
        if (!cleanupValid.value) return;
        const short = (result.value?.persons || []).filter(item => item.observations < cleanupForm.min_observations).map(item => item.id);
        cleanupForm.excluded_ids = [...new Set([...cleanupForm.excluded_ids, ...short])];
      }
      function seek(time) { if (video.value) { video.value.currentTime = time; video.value.play().catch(() => {}); } }
      function showPerson(item) { person.value = item; seek(item.start); }
      const seconds = t => `${Number(t || 0).toFixed(2)} 秒`;
      onMounted(async () => {
        const transferred = window.__identitySourceTask;
        if (transferred && transferred.id) sourceTask.value = transferred;
        window.__identitySourceTask = null;
        try {
          capability.value = await api('/api/identity/status');
          form.tracking_model = capability.value.default_tracking_model || 'legacy';
          if (!capability.value.reid_available?.[form.reid_model] && capability.value.reid_available?.x0_5) form.reid_model = 'x0_5';
        } catch (e) { if (alive) error.value = e.message; }
        await load(); if (alive) timer = setInterval(load, 2000);
      });
      onBeforeUnmount(() => { alive = false; generation++; clearInterval(timer); controller.abort(); xhr?.abort(); });
      return { jobs, selected, selectedId, file, loading, error, capability, uploadProgress, form, result, person, active,
               cleanupBusy, cleanupForm, cleanupRemoved, cleanupValid, cleanResult, selectShort, sourceTask,
               modelNames, modelName, modelHint, canRun, stageNames, statusNames, url, choose, start, select, cancel, deleteJob, deletingId, canDeleteJob, showPerson, seconds, seek, video, abortUpload: () => xhr?.abort() };
    },
    template: `
      <section class="identity-page">
        <div class="identity-heading"><div><small>录像分析</small><h1>人物身份与行为回溯</h1><p>为同一段录像中的人物生成稳定编号，查看出现时段与可见行为。</p></div></div>
        <div class="identity-card">
          <h3>选择录像</h3><p>编号仅在当前录像内有效。遮挡、相似衣着或画面切换可能产生新编号；不确定的关联保留供复核。</p>
          <div class="identity-controls"><input aria-label="人物分析录像" type="file" accept="video/*,.mkv,.avi,.ts" @change="choose" :disabled="loading"><span v-if="sourceTask">已选择运行记录录像：{{ sourceTask.filename }}</span>
            <label>跟踪模型 <select v-model="form.tracking_model" :disabled="loading"><option value="fdta" :disabled="!capability?.tracking_models?.fdta.available">FDTA</option><option value="camel" :disabled="!capability?.tracking_models?.camel.available">CAMELTrack + KPR</option><option value="legacy" :disabled="!capability?.tracking_models?.legacy.available">BoT-SORT + OSNet（原版）</option></select></label>
            <label>检测帧率 <select v-model.number="form.sample_fps" :disabled="loading"><option :value="8">8 FPS</option><option :value="15">15 FPS</option><option :value="30">30 FPS</option><option :value="0">原视频帧率</option></select></label>
            <label v-if="form.tracking_model!=='legacy'"><input type="checkbox" v-model="form.refine_identity" :disabled="loading || !capability?.refinement_available"> 离线身份复核（KPR，实验）</label>
            <label v-if="form.tracking_model==='legacy'">外观模型 <select v-model="form.reid_model" :disabled="loading"><option value="x0_5" :disabled="!capability?.reid_available.x0_5">OSNet 轻量版</option><option value="x1_0" :disabled="!capability?.reid_available.x1_0">OSNet 标准版</option></select></label>
            <label><input type="checkbox" v-model="form.describe" :disabled="loading"> 生成人物行为解释</label>
            <button class="identity-primary" @click="start" :disabled="(!file && !sourceTask) || loading || !canRun">{{ loading ? (sourceTask ? '准备录像…' : '上传 '+uploadProgress+'%') : '开始分析' }}</button>
            <button v-if="loading" @click="abortUpload">取消上传</button>
          </div>
          <p>{{ modelHint }} 首次比较建议先看跟踪结果，再按需勾选行为解释。</p>
          <p v-if="capability && !capability.ready" role="alert">人物分析模型或依赖尚未准备完成，请联系部署人员。</p>
          <p v-if="error" role="alert" class="identity-error">{{ error }}</p>
        </div>
        <div class="identity-layout">
          <aside class="identity-card identity-jobs"><h3>分析记录</h3><p v-if="!jobs.length">尚无分析任务</p>
            <div v-for="job in jobs" :key="job.id" class="identity-job-row"><button class="identity-job" :class="{chosen: selectedId===job.id}" @click="select(job.id)"><b>{{ job.filename }}</b><span>{{ job.cleanup ? '清理版 · ' : '' }}{{ modelName(job) }} · {{ statusNames[job.status] || job.status }} · {{ job.progress }}%</span><small>{{ job.created_at }}</small></button><button class="identity-delete" :disabled="!canDeleteJob(job) || deletingId===job.id" :title="canDeleteJob(job) ? '删除分析记录' : '任务结束后才能删除'" @click="deleteJob(job)">{{ deletingId===job.id ? '删除中…' : '删除' }}</button></div>
          </aside>
          <div class="identity-card identity-detail">
            <p v-if="!selected">选择左侧任务查看结果。</p>
            <template v-else><h2>{{ selected.filename }}</h2><p>使用模型：{{ modelName(selected) }} · {{ stageNames[selected.stage] || statusNames[selected.status] }} · {{ selected.progress }}%</p>
              <progress :value="selected.progress" max="100" style="width:100%"></progress>
              <button v-if="active" @click="cancel" :disabled="selected.status==='cancelling'">取消分析</button>
              <p v-if="selected.error" role="alert" class="identity-error">{{ selected.error }}</p>
              <template v-if="result">
                <p v-if="result.cleanup">清理版：已排除 {{ result.cleanup.removed_ids.length }} 个编号。<button @click="select(result.cleanup.source_job_id)">查看清理前结果</button></p>
                <p>最终 {{ result.persons.length }} 个人物编号 · {{ result.tracklets }} 段可见轨迹<span v-if="(result.tracking_model || 'legacy')==='legacy'"> · {{ result.links.length }} 次身份关联</span></p>
                <p v-if="result.refinement">离线复核：{{ result.refinement.accepted_links }} 次轨迹续接，{{ result.refinement.appearance_splits }} 处外观变化分段，{{ result.refinement.uncertain_links }} 处关联歧义。<a :href="url('raw-tracks.jsonl')" download>原始轨迹</a> · <a :href="url('refinement.json')" download>复核记录</a></p>
                <p v-if="result.sampling">本次采样：{{ result.sampling.effective_fps.toFixed(2) }} FPS；原视频：{{ result.sampling.source_fps.toFixed(2) }} FPS。</p>
                <p v-if="result.lifecycle">已确认 {{ result.lifecycle.confirmed_identities }} 个身份，{{ result.lifecycle.tentative_identities }} 段候选轨迹保留为 ID?，仅解释已确认身份。<a :href="url('lifecycle.json')" download>身份确认记录</a></p>
                <details v-if="result.lifecycle?.candidates?.length"><summary>待确认轨迹（{{ result.lifecycle.candidates.length }} 段）</summary><p>这些轨迹仍保留在视频中，可能是短暂出现的真人、断轨或误检。</p><p v-for="item in result.lifecycle.candidates" :key="item.shot+'-'+item.native_id"><button @click="seek(item.start)">{{ seconds(item.start) }}–{{ seconds(item.end) }}</button> 候选 {{ item.native_id }} · {{ item.observations }} 次观测</p></details>
                <p v-if="result.timings?.model_seconds!=null && result.timings?.description_seconds!=null">跟踪（含加载）{{ result.timings.model_seconds.toFixed(1) }} 秒 · 人物解释 {{ result.timings.description_seconds.toFixed(1) }} 秒（{{ result.timings.description_calls }} 次） · 总耗时 {{ result.timings.total_seconds.toFixed(1) }} 秒</p>
                <details v-if="result.refinement?.review_spans?.length"><summary>遮挡复核时段（{{ result.refinement.review_spans.length }} 段）</summary><p>这些时段人体框重叠较多，外观证据可能不足，请查看视频确认身份。</p><p v-for="(span,index) in result.refinement.review_spans" :key="index"><button @click="seek(span.start)">{{ seconds(span.start) }}–{{ seconds(span.end) }}</button> 原始编号 {{ span.native_ids.join(' / ') }}</p></details>
                <video ref="video" :key="selectedId" controls preload="metadata" class="identity-video" :src="url('annotated.mp4')"></video>
                <p v-if="(result.tracking_model || 'legacy')==='legacy'">黄框 ID? 表示该观测暂时无法可靠绑定。结果视频不含音频。</p>
                <p v-else>结果视频不含音频。黄框 ID? 表示该观测尚未通过身份确认，请结合视频复核。</p>
                <p class="identity-downloads"><a :href="url('annotated.mp4')" download>下载标注视频</a><a :href="url('timeline.csv')" download>人物时间线 CSV</a><a :href="url('result.json')" download>完整报告 JSON</a><a :href="url('tracks.jsonl')" download>逐帧轨迹</a></p>
                <p v-for="warning in result.warnings" :key="warning" class="identity-error">{{ warning }}</p>
                <div class="identity-cleanup"><h3>清理误检编号</h3><p>可按累计观测帧数勾选短暂编号，再逐个取消勾选，保留短暂出现的真实人物；也可直接在下方勾选。生成清理版后，视频、截图和时间线会一起更新；原始结果保留，无需重新推理。</p>
                  <div class="identity-controls"><label>累计观测少于 <input aria-label="最少观测帧数" type="number" min="1" max="10000" step="1" v-model.number="cleanupForm.min_observations" :disabled="cleanupBusy"> 帧</label><button @click="selectShort" :disabled="cleanupBusy || !cleanupValid">勾选短暂编号</button><button @click="cleanupForm.excluded_ids=[]" :disabled="cleanupBusy || !cleanupRemoved.length">清空勾选</button><button class="identity-primary" @click="cleanResult" :disabled="cleanupBusy || !cleanupRemoved.length">{{ cleanupBusy ? '正在提交' : '生成清理版' }}</button></div>
                  <p>将排除 {{ cleanupRemoved.length }} 个编号<span v-if="cleanupRemoved.length">：{{ cleanupRemoved.join('、') }}</span>。只有点击“生成清理版”后才会应用。</p>
                </div>
                <div class="identity-people"><div v-for="item in result.persons" :key="item.id" class="identity-person-card" :class="{excluded:cleanupRemoved.includes(item.id)}"><button @click="showPerson(item)" :class="{chosen:person?.id===item.id}"><img :src="url(item.thumbnail)" alt="人物代表截图"><b>{{ item.id }}</b><small>观测 {{ item.observations }} 帧</small><small>{{ seconds(item.start) }}–{{ seconds(item.end) }}</small><small v-if="item.weak_track">观测较少，需复核</small></button><label><input type="checkbox" :aria-label="'排除 '+item.id" :value="item.id" v-model="cleanupForm.excluded_ids" :disabled="cleanupBusy"> 排除此编号</label><small v-if="cleanupRemoved.includes(item.id)">将排除</small></div></div>
                <div v-if="person" class="identity-person"><h3>{{ person.id }} 的出现时段</h3>
                  <button v-for="interval in person.intervals" :key="interval.tracklet" @click="seek(interval.start)">{{ seconds(interval.start) }}–{{ seconds(interval.end) }}</button>
                  <h3>行为解释</h3><template v-if="person.analysis.status==='ready'"><p>{{ person.analysis.summary }}</p><ul><li v-for="(item,index) in person.analysis.observations" :key="index"><button @click="seek(item.time)">{{ seconds(item.time) }}</button> {{ item.description }}</li></ul><p v-for="(text,index) in person.analysis.uncertainties" :key="index">待核实：{{ text }}</p></template>
                  <p v-else>{{ person.analysis.error || '本次未开启行为解释。' }}</p>
                  <h3>取样证据</h3><div class="identity-evidence"><a v-for="item in person.evidence" :key="item.frame" :href="url(item.scene)" target="_blank" rel="noopener"><img :src="url(item.scene)" :alt="person.id+' 在 '+seconds(item.time)+' 的证据帧'"><span>{{ seconds(item.time) }}</span></a></div>
                </div>
                <details><summary>身份关联与不确定性</summary><template v-if="(result.tracking_model || 'legacy')==='legacy'"><p v-if="!result.links.length">本次没有合并不同短轨迹。</p><p v-for="link in result.links" :key="link.from+'-'+link.to">轨迹 {{ link.from }} → {{ link.to }}；间隔 {{ link.gap_seconds }} 秒，外观距离 {{ link.appearance_distance }}，并通过时空约束。</p><p v-for="(link,index) in result.uncertain_links" :key="index">轨迹 {{ link.from }} 与 {{ link.to }} 存在歧义，未合并。</p></template><p v-else>人物编号由所选跟踪模型关联。同一编号可包含多段可见时段；漏检期间没有补画人体框。</p><p v-for="text in result.limits" :key="text">{{ text }}</p></details>
              </template>
            </template>
          </div>
        </div>
      </section>`
  });
})();
