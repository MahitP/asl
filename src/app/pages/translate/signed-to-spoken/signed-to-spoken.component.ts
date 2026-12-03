import {AsyncPipe} from '@angular/common';
import {ChangeDetectorRef, Component, inject, OnDestroy, OnInit} from '@angular/core';
import {MatTooltipModule} from '@angular/material/tooltip';
import {IonButton, IonIcon} from '@ionic/angular/standalone';
import {TranslocoPipe} from '@jsverse/transloco';
import {Store} from '@ngxs/store';
import {addIcons} from 'ionicons';
import {
  backspaceOutline,
  checkmarkCircleOutline,
  cloudUploadOutline,
  copyOutline,
  flashOutline,
  refreshOutline,
  sparklesOutline,
  trashOutline,
  videocamOutline,
} from 'ionicons/icons';
import {Observable, Subject} from 'rxjs';
import {filter, takeUntil, tap} from 'rxjs/operators';
import {TextToSpeechComponent} from '../../../components/text-to-speech/text-to-speech.component';
import {VideoModule} from '../../../components/video/video.module';
import {SetVideo, StartCamera, StopVideo} from '../../../core/modules/ngxs/store/video/video.actions';
import {VideoStateModel} from '../../../core/modules/ngxs/store/video/video.state';
import {EstimatedPose} from '../../../modules/pose/pose.state';
import {SetSetting} from '../../../modules/settings/settings.actions';
import {
  AslRecognitionMode,
  AslRecognitionService,
  BackendHealthStatus,
  LiveRecognitionState,
} from '../../../modules/translate/asl-recognition.service';
import {
  CopySpokenLanguageText,
  SetInputMode,
  SetSpokenLanguageText,
} from '../../../modules/translate/translate.actions';
import {InputMode} from '../../../modules/translate/translate.state';
import {SignWritingComponent} from '../signwriting/sign-writing.component';

@Component({
  selector: 'app-signed-to-spoken',
  templateUrl: './signed-to-spoken.component.html',
  styleUrls: ['./signed-to-spoken.component.scss'],
  imports: [
    MatTooltipModule,
    SignWritingComponent,
    IonButton,
    TextToSpeechComponent,
    VideoModule,
    IonIcon,
    TranslocoPipe,
    AsyncPipe,
  ],
})
export class SignedToSpokenComponent implements OnInit, OnDestroy {
  private store = inject(Store);
  private cdr = inject(ChangeDetectorRef);
  readonly asl = inject(AslRecognitionService);
  private destroy$ = new Subject<void>();

  videoState$!: Observable<VideoStateModel>;
  inputMode$!: Observable<InputMode>;
  spokenLanguage$!: Observable<string>;
  spokenLanguageText$!: Observable<string>;
  drawSignWriting$!: Observable<boolean>;
  pose$!: Observable<EstimatedPose>;

  health: BackendHealthStatus | null = null;
  live: LiveRecognitionState | null = null;
  mode: AslRecognitionMode = 'letters';
  analyzingVideo = false;
  analyzeError: string | null = null;

  private filePicker: HTMLInputElement | null = null;

  constructor() {
    this.videoState$ = this.store.select<VideoStateModel>(state => state.video);
    this.inputMode$ = this.store.select<InputMode>(state => state.translate.inputMode);
    this.spokenLanguage$ = this.store.select<string>(state => state.translate.spokenLanguage);
    this.spokenLanguageText$ = this.store.select<string>(state => state.translate.spokenLanguageText);
    this.drawSignWriting$ = this.store.select<boolean>(state => state.settings.drawSignWriting);
    this.pose$ = this.store.select<EstimatedPose>(state => state.pose.pose);

    this.store.dispatch(new SetSpokenLanguageText(''));

    addIcons({
      copyOutline,
      videocamOutline,
      cloudUploadOutline,
      backspaceOutline,
      trashOutline,
      sparklesOutline,
      refreshOutline,
      checkmarkCircleOutline,
      flashOutline,
    });
  }

  ngOnInit(): void {
    this.asl.startStreaming();

    this.asl.health$.pipe(takeUntil(this.destroy$)).subscribe(h => {
      this.health = h;
      this.cdr.markForCheck();
    });

    this.asl.mode$.pipe(takeUntil(this.destroy$)).subscribe(m => {
      this.mode = m;
      this.cdr.markForCheck();
    });

    this.asl.live$.pipe(takeUntil(this.destroy$)).subscribe(live => {
      this.live = live;
      this.store.dispatch(new SetSpokenLanguageText(live.transcript || ''));
      this.cdr.markForCheck();
    });

    // Stream live MediaPipe Holistic landmarks to the Python ML engine when using webcam
    this.pose$
      .pipe(
        filter(Boolean),
        tap(pose => {
          const curInput = this.store.selectSnapshot<InputMode>(s => s.translate.inputMode);
          if (curInput === 'webcam') {
            this.asl.sendPoseFrame(pose);
          }
        }),
        takeUntil(this.destroy$)
      )
      .subscribe();
  }

  selectRecognitionMode(mode: AslRecognitionMode): void {
    this.analyzeError = null;
    this.asl.setMode(mode);
    this.store.dispatch(new SetSpokenLanguageText(''));
  }

  switchToWebcam(): void {
    this.analyzeError = null;
    this.asl.sendCommand('clear');
    this.store.dispatch([
      new SetSetting('receiveVideo', true),
      new SetInputMode('webcam'),
      StartCamera,
    ]);
  }

  openVideoUpload(): void {
    if (typeof document === 'undefined') {
      return;
    }
    if (!this.filePicker) {
      this.filePicker = document.createElement('input');
      this.filePicker.type = 'file';
      this.filePicker.accept = 'video/*';
      this.filePicker.addEventListener('change', () => this.onVideoSelected());
    }
    this.filePicker.value = '';
    this.filePicker.click();
  }

  private async onVideoSelected(): Promise<void> {
    const file = this.filePicker?.files?.[0];
    if (!file) {
      return;
    }
    this.analyzeError = null;
    this.analyzingVideo = true;
    const objectUrl = URL.createObjectURL(file);
    this.store.dispatch([StopVideo, new SetInputMode('upload'), new SetVideo(objectUrl)]);
    this.cdr.markForCheck();

    try {
      const transcript = await this.asl.analyzeUploadedVideo(file);
      this.store.dispatch(new SetSpokenLanguageText(transcript));
    } catch (err: any) {
      this.analyzeError = err?.message || 'Video analysis failed';
    } finally {
      this.analyzingVideo = false;
      this.cdr.markForCheck();
    }
  }

  triggerCommand(cmd: 'clear' | 'backspace' | 'space' | 'flush'): void {
    this.asl.sendCommand(cmd);
    if (cmd === 'clear') {
      this.store.dispatch(new SetSpokenLanguageText(''));
    }
  }

  copyTranslation(): void {
    this.store.dispatch(CopySpokenLanguageText);
  }

  ngOnDestroy(): void {
    this.destroy$.next();
    this.destroy$.complete();
    this.asl.stopStreaming();
  }
}
