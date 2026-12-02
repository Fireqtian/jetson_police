/* Direct VST WebRTC playback for embedded camera tiles. */
(() => {
  const sleep = ms => new Promise(resolve => window.setTimeout(resolve, ms));

  async function request(url, options = {}) {
    const response = await fetch(url, {
      cache: 'no-store', credentials: 'same-origin', ...options,
    });
    const text = await response.text();
    let data;
    try { data = text ? JSON.parse(text) : {}; } catch (_) { data = text; }
    if (!response.ok) {
      const reason = data && (data.detail || data.error_message || data.error) || `HTTP ${response.status}`;
      throw new Error(reason);
    }
    return data;
  }

  function create(video, streamId, onState = () => {}) {
    const slot = {
      video, streamId, onState, enabled: false, started: false,
      peerId: '', mediaSessionId: '', pc: null, mediaStream: null,
      pendingCandidates: [], candidatePoll: null,
    };

    function state(message, error = false) {
      if (slot.enabled || error) slot.onState(message, error);
    }

    function post(path, body, keepalive = false) {
      return request(`/api/vst/proxy/${path}`, {
        method: 'POST', keepalive,
        headers: {
          'Content-Type': 'application/json',
          ...(slot.streamId ? { streamId: slot.streamId } : {}),
        },
        body: JSON.stringify(body),
      });
    }

    async function sendLocalCandidate(candidate) {
      if (!slot.enabled || !slot.started) {
        slot.pendingCandidates.push(candidate);
        return;
      }
      try {
        await post('live/iceCandidate', { peerId: slot.peerId, candidate });
      } catch (error) {
        if (slot.enabled) state(`ICE 候选发送失败：${error.message}`, true);
      }
    }

    async function pollRemoteCandidates() {
      const seen = new Set();
      for (let attempt = 0; slot.enabled && slot.pc && attempt < 30; attempt += 1) {
        if (['connected', 'completed', 'failed', 'closed'].includes(slot.pc.iceConnectionState)) break;
        try {
          const query = new URLSearchParams({ peerId: slot.peerId });
          const result = await request(`/api/vst/proxy/live/iceCandidate?${query}`, {
            headers: { streamId: slot.streamId },
          });
          const candidates = Array.isArray(result) ? result : (result.candidates || []);
          for (const candidate of candidates) {
            const key = `${candidate.candidate}|${candidate.sdpMid}|${candidate.sdpMLineIndex}`;
            if (seen.has(key)) continue;
            seen.add(key);
            if (slot.enabled && slot.pc) await slot.pc.addIceCandidate(new RTCIceCandidate(candidate));
          }
        } catch (error) {
          if (slot.enabled) state(`读取 ICE 候选失败：${error.message}`, true);
          return;
        }
        await sleep(350);
      }
    }

    async function start() {
      if (slot.enabled) return;
      slot.enabled = true;
      slot.started = false;
      slot.pendingCandidates = [];
      slot.mediaSessionId = '';
      slot.peerId = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`)
        .replace(/[^a-zA-Z0-9_-]/g, '');
      state('连接中');

      try {
        const query = new URLSearchParams({ peerId: slot.peerId });
        const ice = await request(`/api/vst/proxy/live/iceServers?${query}`);
        if (!slot.enabled) return;
        slot.pc = new RTCPeerConnection({ iceServers: ice.iceServers || [] });
        slot.pc.addTransceiver('video', { direction: 'recvonly' });
        slot.pc.addTransceiver('audio', { direction: 'recvonly' });
        slot.pc.ontrack = event => {
          if (!slot.enabled) return;
          if (!slot.mediaStream) slot.mediaStream = event.streams[0] || new MediaStream();
          if (!event.streams[0] && !slot.mediaStream.getTracks().includes(event.track)) {
            slot.mediaStream.addTrack(event.track);
          }
          slot.video.srcObject = slot.mediaStream;
          slot.video.play().catch(() => {});
        };
        slot.pc.onicecandidate = event => {
          if (event.candidate) sendLocalCandidate(event.candidate.toJSON());
        };
        slot.pc.oniceconnectionstatechange = () => {
          if (!slot.enabled || !slot.pc) return;
          const connectionState = slot.pc.iceConnectionState;
          if (connectionState === 'connected' || connectionState === 'completed') state('在线');
          else if (connectionState === 'failed') state('WebRTC 连接失败', true);
        };
        slot.pc.onconnectionstatechange = () => {
          if (slot.enabled && slot.pc && slot.pc.connectionState === 'failed') state('媒体连接失败', true);
        };

        const offer = await slot.pc.createOffer();
        await slot.pc.setLocalDescription(offer);
        const answer = await post('live/stream/start', {
          streamId: slot.streamId,
          peerId: slot.peerId,
          options: {
            quality: 'auto', rtptransport: 'udp', timeout: 60,
            composite: { doComposite: false, streamIds: [] },
          },
          sessionDescription: { type: offer.type, sdp: offer.sdp },
        });
        if (!answer.sdp || !answer.type) throw new Error(answer.error_message || 'VST 未返回 SDP answer');
        slot.mediaSessionId = answer.mediaSessionId || '';
        slot.started = true;
        if (!slot.enabled) {
          if (slot.mediaSessionId) {
            await post('live/stream/stop', { peerId: slot.peerId, mediaSessionId: slot.mediaSessionId }, true);
          }
          return;
        }
        await slot.pc.setRemoteDescription({ type: answer.type, sdp: answer.sdp });
        for (const candidate of slot.pendingCandidates.splice(0)) await sendLocalCandidate(candidate);
        slot.candidatePoll = pollRemoteCandidates();
        state('等待视频');
      } catch (error) {
        const reportError = slot.enabled;
        await stop(true);
        if (reportError) slot.onState(`连接失败：${error.message}`, true);
      }
    }

    async function stop(preserveError = false) {
      const wasStarted = slot.started;
      const peerId = slot.peerId;
      const mediaSessionId = slot.mediaSessionId;
      slot.enabled = false;
      slot.started = false;
      if (slot.pc) {
        slot.pc.ontrack = null;
        slot.pc.onicecandidate = null;
        slot.pc.close();
        slot.pc = null;
      }
      if (slot.mediaStream) slot.mediaStream.getTracks().forEach(track => track.stop());
      slot.mediaStream = null;
      slot.video.pause();
      slot.video.srcObject = null;
      if (wasStarted && peerId && mediaSessionId) {
        try {
          await post('live/stream/stop', { peerId, mediaSessionId }, preserveError);
        } catch (_) { }
      }
      if (!preserveError) slot.onState('已关闭', false);
    }

    return { start, stop };
  }

  function streamIdFromUri(uri) {
    try {
      const match = new URL(uri || '').pathname.match(/^\/live\/([a-z0-9-]+)$/i);
      return match ? match[1] : '';
    } catch (_) {
      return '';
    }
  }

  window.VSTWebRTCPlayer = { create, streamIdFromUri };
})();
