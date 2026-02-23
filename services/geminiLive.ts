import { FilesetResolver, HandLandmarker, HandLandmarkerResult } from "@mediapipe/tasks-vision";

// Kept for type compatibility if needed, though we won't use it
export type ImageSegmenterResult = any;

export class HandDetectionService {
  private handLandmarker: HandLandmarker | null = null;
  private video: HTMLVideoElement | null = null;
  private lastVideoTime = -1;
  private lastProcessTime = 0;
  private processInterval = 33; // Limit to ~30 FPS
  private animationFrameId: number | null = null;
  private onResults: (handResult: HandLandmarkerResult, segResult: ImageSegmenterResult | null) => void;

  constructor(onResults: (handResult: HandLandmarkerResult, segResult: ImageSegmenterResult | null) => void) {
    this.onResults = onResults;
  }

  async initialize() {
    try {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );
      
      this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.2, 
        minHandPresenceConfidence: 0.2,  
        minTrackingConfidence: 0.2       
      });
      
      // ImageSegmenter removed for performance and to restore camera background

      console.log("MediaPipe Vision tasks loaded");
    } catch (error) {
      console.error("Error loading MediaPipe:", error);
      throw error;
    }
  }

  start(videoElement: HTMLVideoElement) {
    this.video = videoElement;
    this.detectLoop();
  }

  stop() {
    if (this.animationFrameId) {
      cancelAnimationFrame(this.animationFrameId);
      this.animationFrameId = null;
    }
    this.handLandmarker?.close();
  }

  private detectLoop = () => {
    if (this.video && this.handLandmarker) {
      const now = performance.now();
      if (now - this.lastProcessTime >= this.processInterval) {
        if (this.video.currentTime !== this.lastVideoTime && this.video.videoWidth > 0) {
          this.lastVideoTime = this.video.currentTime;
          this.lastProcessTime = now;
          const handResults = this.handLandmarker.detectForVideo(this.video, now);
          // No segmentation
          this.onResults(handResults, null);
        }
      }
    }
    this.animationFrameId = requestAnimationFrame(this.detectLoop);
  };
}