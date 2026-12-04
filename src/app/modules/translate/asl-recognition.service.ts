import {HttpClient} from '@angular/common/http';
import {inject, Injectable, OnDestroy} from '@angular/core';
import {BehaviorSubject, firstValueFrom} from 'rxjs';
import {EstimatedPose, PoseLandmark} from '../pose/pose.state';

export type AslRecognitionMode = 'letters' | 'words';

export interface TopCandidate {
  label: string;
  confidence: number;
}

export interface BackendHealthStatus {
  connected: boolean;
  device: string;
  letterModelLoaded: boolean;
  letterClasses: number;
  wordModelLoaded: boolean;
  wordClasses: number;
  ollamaAvailable: boolean;
  ollamaModel: string | null;
}

export interface LiveRecognitionState {
  event: string;
  mode: AslRecognitionMode;
  rawPrediction: string | null;
  confidence: number;
  top5: TopCandidate[];
  unknownSign: boolean;
  unknownMessage: string;
  currentWord: string;
  glossTokens: string[];
  spotterState: string;
  handsVisible: boolean;
  transcript: string;
  translationSource: string | null;
}

const INITIAL_HEALTH: BackendHealthStatus = {
  connected: false,
  device: 'cpu',
  letterModelLoaded: false,
  letterClasses: 0,
  wordModelLoaded: false,
  wordClasses: 0,
  ollamaAvailable: false,
  ollamaModel: null,
};

const INITIAL_LIVE: LiveRecognitionState = {
  event: 'idle',
  mode: 'letters',
  rawPrediction: null,
  confidence: 0,
  top5: [],
  unknownSign: false,
  unknownMessage: '',
  currentWord: '',
  glossTokens: [],
  spotterState: 'idle',
  handsVisible: false,
  transcript: '',
  translationSource: null,
};

@Injectable({
  providedIn: 'root',
})
export class AslRecognitionService implements OnDestroy {
  private http = inject(HttpClient);

  readonly apiBase = 'http://localhost:8910';
  readonly wsUrl = 'ws://localhost:8910/ws/recognize';

  readonly health$ = new BehaviorSubject<BackendHealthStatus>(INITIAL_HEALTH);
  readonly live$ = new BehaviorSubject<LiveRecognitionState>(INITIAL_LIVE);
  readonly mode$ = new BehaviorSubject<AslRecognitionMode>('letters');

  private ws: WebSocket | null = null;
  private awaitingAck = false;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private healthTimer: ReturnType<typeof setInterval> | null = null;
  private active = false;

  startStreaming(): void {
    this.active = true;
    this.pollHealth();
    if (!this.healthTimer) {
      this.healthTimer = setInterval(() => this.pollHealth(), 6000);
    }
    this.connectSocket();
  }

  stopStreaming(): void {
    this.active = false;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.healthTimer) {
      clearInterval(this.healthTimer);
      this.healthTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.awaitingAck = false;
  }

  setMode(mode: AslRecognitionMode): void {
    this.mode$.next(mode);
    this.live$.next({
      ...INITIAL_LIVE,
      mode,
    });
    this.sendJson({type: 'set_mode', mode});
  }

  sendCommand(command: 'clear' | 'backspace' | 'space' | 'flush'): void {
    this.sendJson({type: 'command', command});
  }

  sendPoseFrame(pose: EstimatedPose): void {
    if (!this.active || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return;
    }
    // Backpressure guard: never pile up stale landmark frames
    if (this.awaitingAck) {
      return;
    }

    const mode = this.mode$.value;
    const width = pose.image?.width || 1280;
    const height = pose.image?.height || 720;

    const serialize = (lms?: PoseLandmark[]) =>
      lms
        ? lms.map(l => ({
            x: Number(l.x.toFixed(5)),
            y: Number(l.y.toFixed(5)),
            z: Number(l.z.toFixed(5)),
            ...(l.visibility !== undefined ? {visibility: Number(l.visibility.toFixed(3))} : {}),
          }))
        : null;

    const payload: Record<string, unknown> = {
      type: 'frame',
      width,
      height,
      leftHandLandmarks: serialize(pose.leftHandLandmarks),
      rightHandLandmarks: serialize(pose.rightHandLandmarks),
    };

    if (mode === 'words') {
      payload['poseLandmarks'] = serialize(pose.poseLandmarks);
      payload['faceLandmarks'] = serialize(pose.faceLandmarks);
    }

    this.awaitingAck = true;
    this.ws.send(JSON.stringify(payload));
  }

  async analyzeUploadedVideo(file: File): Promise<string> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('mode', this.mode$.value);

    const res = await firstValueFrom(
      this.http.post<{
        transcript?: string;
        top5?: TopCandidate[];
        gloss_tokens?: string[];
        error?: string;
      }>(`${this.apiBase}/analyze_video`, formData)
    );

    if (res.error) {
      throw new Error(res.error);
    }

    const transcript = res.transcript || '';
    const top5 = res.top5 || [];
    this.live$.next({
      ...this.live$.value,
      event: 'video_analyzed',
      rawPrediction: top5[0]?.label || null,
      confidence: top5[0]?.confidence || 0,
      top5,
      glossTokens: res.gloss_tokens || [],
      transcript,
    });
    return transcript;
  }

  async pollHealth(): Promise<void> {
    try {
      const h = await firstValueFrom(this.http.get<any>(`${this.apiBase}/health`));
      this.health$.next({
        connected: Boolean(this.ws && this.ws.readyState === WebSocket.OPEN) || h?.status === 'ok',
        device: h?.device || 'cpu',
        letterModelLoaded: Boolean(h?.letter_model?.loaded),
        letterClasses: Number(h?.letter_model?.num_classes || 0),
        wordModelLoaded: Boolean(h?.word_model?.loaded),
        wordClasses: Number(h?.word_model?.num_classes || 0),
        ollamaAvailable: Boolean(h?.ollama?.available),
        ollamaModel: h?.ollama?.model || null,
      });
    } catch {
      this.health$.next({...this.health$.value, connected: false});
    }
  }

  private connectSocket(): void {
    if (!this.active || typeof WebSocket === 'undefined') {
      return;
    }
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    try {
      const socket = new WebSocket(this.wsUrl);
      this.ws = socket;

      socket.onopen = () => {
        this.awaitingAck = false;
        this.health$.next({...this.health$.value, connected: true});
        this.sendJson({type: 'set_mode', mode: this.mode$.value});
      };

      socket.onmessage = ev => {
        this.awaitingAck = false;
        try {
          const msg = JSON.parse(ev.data);
          this.handleBackendMessage(msg);
        } catch {
          // Ignore malformed message
        }
      };

      socket.onclose = () => {
        this.awaitingAck = false;
        this.health$.next({...this.health$.value, connected: false});
        if (this.active) {
          this.reconnectTimer = setTimeout(() => this.connectSocket(), 2000);
        }
      };

      socket.onerror = () => {
        this.awaitingAck = false;
      };
    } catch {
      if (this.active) {
        this.reconnectTimer = setTimeout(() => this.connectSocket(), 2000);
      }
    }
  }

  private handleBackendMessage(msg: any): void {
    if (msg.letter_model || msg.word_model) {
      this.health$.next({
        connected: true,
        device: msg.device || this.health$.value.device,
        letterModelLoaded: Boolean(msg.letter_model?.loaded),
        letterClasses: Number(msg.letter_model?.num_classes || 0),
        wordModelLoaded: Boolean(msg.word_model?.loaded),
        wordClasses: Number(msg.word_model?.num_classes || 0),
        ollamaAvailable: Boolean(msg.ollama?.available),
        ollamaModel: msg.ollama?.model || null,
      });
    }

    if (msg.event === 'connected' || msg.event === 'mode_changed') {
      return;
    }

    const mode: AslRecognitionMode = msg.mode === 'words' ? 'words' : 'letters';
    const rawPrediction = mode === 'letters' ? msg.raw_letter || null : msg.raw_word || null;
    const handsVisible =
      mode === 'letters' ? msg.event !== 'no_hand' : Boolean(msg.hands_visible);

    this.live$.next({
      event: msg.event || 'update',
      mode,
      rawPrediction,
      confidence: Number(msg.confidence || 0),
      top5: Array.isArray(msg.top5) ? msg.top5 : [],
      unknownSign: mode === 'words' && Boolean(msg.unknown_sign),
      unknownMessage: mode === 'words' ? msg.unknown_message || '' : '',
      currentWord: msg.current_word || '',
      glossTokens: Array.isArray(msg.gloss_tokens) ? msg.gloss_tokens : [],
      spotterState: msg.spotter_state || (handsVisible ? 'tracking' : 'idle'),
      handsVisible,
      transcript: typeof msg.transcript === 'string' ? msg.transcript : this.live$.value.transcript,
      translationSource: msg.translation_source || this.live$.value.translationSource,
    });
  }

  private sendJson(obj: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(obj));
    }
  }

  ngOnDestroy(): void {
    this.stopStreaming();
  }
}
