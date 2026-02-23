import React, { useEffect, useRef, useState, useCallback } from 'react';
import { Hand, Loader2, Download, Trash2, Camera, MoveHorizontal, ScanEye, ArrowLeftRight, ChevronLeft } from 'lucide-react';
import { HandDetectionService, ImageSegmenterResult } from '../services/geminiLive';
import type { HandLandmarkerResult } from '@mediapipe/tasks-vision';

const TARGET_ASPECT = 4 / 5;
const MIN_HAND_SEPARATION = 0.02;

type Axis = 'x' | 'y';
type AppState = 'IDLE' | 'COUNTDOWN' | 'LOCKED';
type EffectType = 'RECT' | 'FISHEYE';

interface DistortionParams {
  type: 'RECT';
  axis: Axis;
  srcMin: number;
  srcMax: number;
  dstMin: number;
  dstMax: number;
}

interface FisheyeParams {
  type: 'FISHEYE';
  cx: number;
  cy: number;
  size: number;
  mag: number;
}

// --- WEBGL SHADERS ---

const VERTEX_SHADER = `
attribute vec2 position;
varying vec2 v_texCoord;
void main() {
  // Map -1..1 to 0..1
  v_texCoord = position * 0.5 + 0.5;
  // Invert Y for texture sampling to match Canvas coords
  v_texCoord.y = 1.0 - v_texCoord.y; 
  gl_Position = vec4(position, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `
precision mediump float;

varying vec2 v_texCoord;
uniform sampler2D u_image;
uniform vec4 u_crop; // x, y, w, h in texture UV space (0..1)
uniform int u_effectType; // 0=None, 1=Rect, 2=Fisheye
uniform vec4 u_rectParams; // axis(0=x,1=y), srcMin, srcMax, unused
uniform vec4 u_rectDest;   // dstMin, dstMax, unused, unused
uniform vec4 u_fisheyeParams; // cx, cy, size, mag

float map(float value, float min1, float max1, float min2, float max2) {
  return min2 + (value - min1) * (max2 - min2) / (max1 - min1);
}

void main() {
  // 1. Calculate the 'virtual' UV in the cropped space
  // The v_texCoord goes 0..1 across the canvas. 
  
  // Base texture coordinate if we just drew the crop
  // This maps the 0..1 canvas to the u_crop rect of the source texture.
  vec2 texUV = vec2(
      u_crop.x + v_texCoord.x * u_crop.z,
      u_crop.y + v_texCoord.y * u_crop.w
  );

  vec2 sourceUV = v_texCoord; // The 0..1 coordinate we want to sample FROM
  
  // --- RECT EFFECT ---
  if (u_effectType == 1) {
      float axis = u_rectParams.x; // 0.0 or 1.0
      float sMin = u_rectParams.y;
      float sMax = u_rectParams.z;
      float dMin = u_rectDest.x;
      float dMax = u_rectDest.y;
      
      if (axis < 0.5) { // X Axis
          if (v_texCoord.x < dMin) {
             sourceUV.x = map(v_texCoord.x, 0.0, dMin, 0.0, sMin);
          } else if (v_texCoord.x < dMax) {
             sourceUV.x = map(v_texCoord.x, dMin, dMax, sMin, sMax);
          } else {
             sourceUV.x = map(v_texCoord.x, dMax, 1.0, sMax, 1.0);
          }
      } else { // Y Axis
          if (v_texCoord.y < dMin) {
             sourceUV.y = map(v_texCoord.y, 0.0, dMin, 0.0, sMin);
          } else if (v_texCoord.y < dMax) {
             sourceUV.y = map(v_texCoord.y, dMin, dMax, sMin, sMax);
          } else {
             sourceUV.y = map(v_texCoord.y, dMax, 1.0, sMax, 1.0);
          }
      }
  } 
  // --- FISHEYE EFFECT ---
  else if (u_effectType == 2) {
      // Hack: we hardcoded 720x900 canvas (0.8 aspect)
      float canvasAspect = 0.8; 
      
      vec2 center = vec2(u_fisheyeParams.x, u_fisheyeParams.y);
      float size = u_fisheyeParams.z;
      float mag = u_fisheyeParams.w;
      
      vec2 d = v_texCoord - center;
      d.y /= canvasAspect; // normalize Y to be proportional to X width
      
      float dist = length(d);
      
      if (dist < size) {
          float dNorm = dist / size;
          float sNorm = pow(dNorm, mag);
          float srcDist = sNorm * size;
          
          if (dist > 0.001) {
              float ratio = srcDist / dist;
              vec2 offset = d * ratio;
              offset.y *= canvasAspect; // restore aspect
              sourceUV = center + offset;
          }
      }
  }

  // Final mapping to actual texture crop
  vec2 finalUV = vec2(
      u_crop.x + sourceUV.x * u_crop.z,
      u_crop.y + sourceUV.y * u_crop.w
  );

  vec4 color = texture2D(u_image, finalUV);
  
  // Contrast/Sat boost for better look
  vec3 finalColor = (color.rgb - 0.5) * 1.1 + 0.5;
  float gray = dot(finalColor, vec3(0.299, 0.587, 0.114));
  finalColor = mix(vec3(gray), finalColor, 1.2);
  
  gl_FragColor = vec4(finalColor, 1.0);
}
`;

export const ElasticCamera: React.FC = () => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  
  // App State
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [appState, setAppState] = useState<AppState>('IDLE');
  
  // User Selection State
  const [selectedMode, setSelectedMode] = useState<EffectType | null>(null);

  const [activeEffect, setActiveEffect] = useState<EffectType | null>(null);
  const [countdown, setCountdown] = useState(5);
  
  // Logic State
  const detectionServiceRef = useRef<HandDetectionService | null>(null);
  const prevEffectRef = useRef<EffectType | null>(null);
  
  // Locked Params
  const lockedParamsRef = useRef<DistortionParams | FisheyeParams | null>(null);
  const initialRectRef = useRef<{ axis: Axis, srcMin: number, srcMax: number } | null>(null);
  
  // Refs for Live Tracking
  const handsRef = useRef<{ p1: {x: number, y: number}, p2: {x: number, y: number} }>({ 
    p1: {x: 0.5, y: 0.5}, p2: {x: 0.5, y: 0.5} 
  });
  const palmRef = useRef<{ x: number, y: number, size: number }>({ x: 0.5, y: 0.5, size: 0.2 });
  const videoInfoRef = useRef<{ width: number, height: number, cropX: number, cropY: number, cropW: number, cropH: number } | null>(null);
  const countdownRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // WebGL Context Refs
  const glRef = useRef<WebGLRenderingContext | null>(null);
  const programRef = useRef<WebGLProgram | null>(null);
  const videoTextureRef = useRef<WebGLTexture | null>(null);

  // State Ref for loop access
  const stateRef = useRef({ appState, selectedMode });
  useEffect(() => {
      stateRef.current = { appState, selectedMode };
  }, [appState, selectedMode]);

  const processResults = (handRes: HandLandmarkerResult, segRes: ImageSegmenterResult | null) => {
    if (!videoInfoRef.current) return;
    
    // Access latest state via ref to avoid closure staleness
    const { appState: currentAppState, selectedMode: currentMode } = stateRef.current;

    if (currentAppState === 'LOCKED') return;

    // If no mode is selected, we don't process gestures for effects
    if (!currentMode) {
        // We can't access activeEffect state safely here to check if it's null, 
        // but calling setter is safe (React batches/bails out).
        // However, we should be careful not to spam state updates.
        // For simplicity in this loop, we just assume if no mode, no effect.
        // We'll trust the logic below to clear it if needed, or clear it when switching modes (handled in handler).
        return;
    }

    // Process Hands
    if (!handRes || !handRes.landmarks || handRes.landmarks.length === 0) {
        setActiveEffect(null);
        return;
    }

    const { width, height, cropX, cropY, cropW, cropH } = videoInfoRef.current;
    
    const mapToCrop = (vx: number, vy: number) => {
        const px = vx * width;
        const py = vy * height;
        return {
            x: (px - cropX) / cropW,
            y: (py - cropY) / cropH
        };
    };
      
    // RECT DETECTION (2 Hands)
    if (currentMode === 'RECT' && handRes.landmarks.length === 2) {
        const h1 = handRes.landmarks[0][5];
        const h2 = handRes.landmarks[1][5];
        const p1 = mapToCrop(h1.x, h1.y);
        const p2 = mapToCrop(h2.x, h2.y);
        handsRef.current = { p1, p2 };
        setActiveEffect('RECT');
        return;
    } 
    
    // FISHEYE DETECTION (1 Hand Open)
    if (currentMode === 'FISHEYE' && handRes.landmarks.length === 1) {
        const lm = handRes.landmarks[0];
        const dist = (i1: number, i2: number) => {
            const p1 = lm[i1]; const p2 = lm[i2];
            return Math.sqrt(Math.pow(p1.x-p2.x, 2) + Math.pow(p1.y-p2.y, 2));
        };
        const tips = [8, 12, 16, 20];
        const pips = [6, 10, 14, 18];
        const avgTipDist = tips.reduce((acc, i) => acc + dist(0, i), 0);
        const avgPipDist = pips.reduce((acc, i) => acc + dist(0, i), 0);
        
        // Lower threshold from 1.3 to 1.1 to make detection more sensitive
        if (avgTipDist > avgPipDist * 1.1) {
            const middle = lm[9];
            const center = mapToCrop(middle.x, middle.y);
            
            // Calculate spread between thumb tip (4) and pinky tip (20)
            const rawSpread = dist(4, 20);
            
            // Scale based on crop zoom to ensure visual consistency
            const zoomFactor = width / cropW; 
            const spread = rawSpread * zoomFactor;

            // Map spread to radius size. 
            // Allows radius to grow with hand opening.
            const size = Math.max(0.15, Math.min(0.8, spread * 1.5));

            palmRef.current = { x: center.x, y: center.y, size };
            setActiveEffect('FISHEYE');
            return;
        }
    }
    
    // If we are in a specific mode but the gesture doesn't match, clear active effect
    setActiveEffect(null);
  };

  // Ref to hold the latest version of processResults
  const processResultsRef = useRef(processResults);
  useEffect(() => {
      processResultsRef.current = processResults;
  }); // Update on every render

  // Initialize MediaPipe and Camera
  useEffect(() => {
    const init = async () => {
      const service = new HandDetectionService((handRes, segRes) => {
         // Always call the latest function reference
         processResultsRef.current(handRes, segRes);
      });
      try {
        await service.initialize();
        detectionServiceRef.current = service;
        setIsModelLoading(false);
        startCamera(service);
      } catch (e) {
        console.error("Initialization failed", e);
      }
    };
    init();
    return () => detectionServiceRef.current?.stop();
  }, []);

  const startCamera = async (service: HandDetectionService) => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } } 
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
            videoRef.current?.play();
            service.start(videoRef.current!);
            initWebGL(); 
        };
      }
    } catch (err) {
      console.error("Camera denied", err);
    }
  };

  const initWebGL = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    
    const gl = canvas.getContext('webgl', { preserveDrawingBuffer: true });
    if (!gl) return;
    glRef.current = gl;

    const createShader = (type: number, source: string) => {
        const shader = gl.createShader(type);
        if(!shader) return null;
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            console.error(gl.getShaderInfoLog(shader));
            gl.deleteShader(shader);
            return null;
        }
        return shader;
    };

    const vert = createShader(gl.VERTEX_SHADER, VERTEX_SHADER);
    const frag = createShader(gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
    if (!vert || !frag) return;

    const program = gl.createProgram();
    if (!program) return;
    gl.attachShader(program, vert);
    gl.attachShader(program, frag);
    gl.linkProgram(program);
    gl.useProgram(program);
    programRef.current = program;

    // Buffer (Quad)
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(
        gl.ARRAY_BUFFER,
        new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
        gl.STATIC_DRAW
    );
    const positionLoc = gl.getAttribLocation(program, "position");
    gl.enableVertexAttribArray(positionLoc);
    gl.vertexAttribPointer(positionLoc, 2, gl.FLOAT, false, 0, 0);

    // Video Texture
    const vTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, vTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    videoTextureRef.current = vTexture;
  };

  // --- Countdown Logic ---
  useEffect(() => {
    if (appState === 'LOCKED') return;
    const currentEffect = activeEffect;
    const previousEffect = prevEffectRef.current;

    if (currentEffect && previousEffect && currentEffect !== previousEffect) {
        setAppState('IDLE');
        setCountdown(5);
        initialRectRef.current = null;
    } else if (currentEffect) {
      if (appState === 'IDLE') {
        setAppState('COUNTDOWN');
        setCountdown(5);

        // Capture initial state for RECT to allow both squeeze and stretch
        if (currentEffect === 'RECT') {
            const { p1, p2 } = handsRef.current;
            const dx = Math.abs(p1.x - p2.x);
            const dy = Math.abs(p1.y - p2.y);
            const axis = dx > dy * 0.8 ? 'x' : 'y';
            const v1 = axis === 'x' ? p1.x : p1.y;
            const v2 = axis === 'x' ? p2.x : p2.y;
            let srcMin = Math.min(v1, v2);
            let srcMax = Math.max(v1, v2);
            // Ensure safe width
            if (srcMax - srcMin < 0.05) {
                const c = (srcMin + srcMax) / 2;
                srcMin = c - 0.025;
                srcMax = c + 0.025;
            }
            initialRectRef.current = { axis, srcMin, srcMax };
        }
      }
    } else {
      if (appState === 'COUNTDOWN') {
        setAppState('IDLE');
        setCountdown(5);
        initialRectRef.current = null;
      }
    }
    prevEffectRef.current = currentEffect;
  }, [activeEffect, appState]);

  useEffect(() => {
    if (appState === 'COUNTDOWN') {
      const interval = setInterval(() => {
        setCountdown((prev) => {
          if (prev <= 1) {
            clearInterval(interval);
            captureDistortion();
            setAppState('LOCKED');
            return 0;
          }
          return prev - 1;
        });
      }, 1000);
      countdownRef.current = interval;
      return () => clearInterval(interval);
    }
  }, [appState]);

  // Reset selected mode when appState resets, OR handle explicit reset
  const handleReset = () => {
      setAppState('IDLE');
      lockedParamsRef.current = null;
      initialRectRef.current = null;
      setActiveEffect(null);
      // We do NOT reset selectedMode here, user stays in current mode until they hit back
  };

  const handleBackToMenu = () => {
      handleReset();
      setSelectedMode(null);
  };

  const captureDistortion = () => {
    if (activeEffect === 'RECT' && initialRectRef.current) {
        const { p1, p2 } = handsRef.current;
        const { axis, srcMin, srcMax } = initialRectRef.current;
        
        const v1 = axis === 'x' ? p1.x : p1.y;
        const v2 = axis === 'x' ? p2.x : p2.y;
        let dstMin = Math.min(v1, v2);
        let dstMax = Math.max(v1, v2);
        const center = (dstMin + dstMax) / 2;
        if (dstMax - dstMin < MIN_HAND_SEPARATION) {
            dstMin = center - MIN_HAND_SEPARATION / 2;
            dstMax = center + MIN_HAND_SEPARATION / 2;
        }
        lockedParamsRef.current = {
            type: 'RECT', axis, dstMin, dstMax, srcMin, srcMax
        };
    } else if (activeEffect === 'FISHEYE') {
        const { x, y, size } = palmRef.current;
        lockedParamsRef.current = {
            type: 'FISHEYE', cx: x, cy: y, size: size, mag: 2.0
        };
    }
  };

  const handleDownload = () => {
      if (canvasRef.current) {
          const tempCanvas = document.createElement('canvas');
          tempCanvas.width = canvasRef.current.width;
          tempCanvas.height = canvasRef.current.height;
          const ctx = tempCanvas.getContext('2d');
          
          if (ctx) {
              ctx.translate(tempCanvas.width, 0);
              ctx.scale(-1, 1);
              ctx.drawImage(canvasRef.current, 0, 0);
              
              const link = document.createElement('a');
              link.download = `elastic-snap-${Date.now()}.jpg`;
              link.href = tempCanvas.toDataURL('image/jpeg', 0.9);
              link.click();
          }
      }
  };

  // --- RENDER LOOP ---
  const animate = useCallback(() => {
    const gl = glRef.current;
    const program = programRef.current;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const overlay = overlayRef.current;
    
    if (gl && program && video && video.readyState >= 2 && canvas && overlay) {
        
        // 1. Setup sizes
        const renderWidth = 720; 
        const renderHeight = 900; 
        if (canvas.width !== renderWidth || canvas.height !== renderHeight) {
            canvas.width = renderWidth;
            canvas.height = renderHeight;
            overlay.width = renderWidth;
            overlay.height = renderHeight;
            gl.viewport(0, 0, renderWidth, renderHeight);
        }

        // 2. Calc Crop
        const videoW = video.videoWidth;
        const videoH = video.videoHeight;
        const videoAspect = videoW / videoH;
        let cropW, cropH, cropX, cropY;
        if (videoAspect > TARGET_ASPECT) {
            cropH = videoH;
            cropW = videoH * TARGET_ASPECT;
            cropX = (videoW - cropW) / 2;
            cropY = 0;
        } else {
            cropW = videoW;
            cropH = videoW / TARGET_ASPECT;
            cropX = 0;
            cropY = (videoH - cropH) / 2;
        }
        videoInfoRef.current = { width: videoW, height: videoH, cropX, cropY, cropW, cropH };

        // 3. WebGL Draw (Bottom Layer)
        
        // Update Video Texture
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, videoTextureRef.current);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
        
        // Determine uniforms
        let effectType = 0; // 0=None
        let rectParams = [0, 0, 0, 0];
        let rectDest = [0, 0, 0, 0];
        let fisheyeParams = [0, 0, 0, 0];

        // Params Source
        let params: DistortionParams | FisheyeParams | null = null;
        if (appState === 'LOCKED' && lockedParamsRef.current) {
            params = lockedParamsRef.current;
        } else if (appState === 'COUNTDOWN') {
            if (activeEffect === 'RECT') {
                const { p1, p2 } = handsRef.current;
                
                // Use initial locked source coords if available, otherwise current (identity)
                let srcMin, srcMax, axis;
                
                if (initialRectRef.current) {
                    srcMin = initialRectRef.current.srcMin;
                    srcMax = initialRectRef.current.srcMax;
                    axis = initialRectRef.current.axis;
                } else {
                    const dx = Math.abs(p1.x - p2.x);
                    const dy = Math.abs(p1.y - p2.y);
                    axis = dx > dy * 0.8 ? 'x' : 'y';
                    const v1 = axis === 'x' ? p1.x : p1.y;
                    const v2 = axis === 'x' ? p2.x : p2.y;
                    srcMin = Math.min(v1, v2);
                    srcMax = Math.max(v1, v2);
                }

                // Dest depends on current hands
                const v1 = axis === 'x' ? p1.x : p1.y;
                const v2 = axis === 'x' ? p2.x : p2.y;
                let dstMin = Math.min(v1, v2);
                let dstMax = Math.max(v1, v2);
                const center = (dstMin + dstMax) / 2;
                if (dstMax - dstMin < MIN_HAND_SEPARATION) {
                    dstMin = center - MIN_HAND_SEPARATION / 2;
                    dstMax = center + MIN_HAND_SEPARATION / 2;
                }
                params = { type: 'RECT', axis, srcMin, srcMax, dstMin, dstMax };
            } else if (activeEffect === 'FISHEYE') {
                params = { type: 'FISHEYE', cx: palmRef.current.x, cy: palmRef.current.y, size: palmRef.current.size, mag: 2.0 };
            }
        }

        // Fill Uniforms
        if (params) {
            if (params.type === 'RECT') {
                effectType = 1;
                rectParams = [params.axis === 'x' ? 0.0 : 1.0, params.srcMin, params.srcMax, 0];
                rectDest = [params.dstMin, params.dstMax, 0, 0];
            } else if (params.type === 'FISHEYE') {
                effectType = 2;
                fisheyeParams = [params.cx, params.cy, params.size, params.mag];
            }
        }

        gl.useProgram(program);

        // Set Uniforms
        gl.uniform1i(gl.getUniformLocation(program, "u_image"), 0);
        
        gl.uniform1i(gl.getUniformLocation(program, "u_effectType"), effectType);
        gl.uniform4fv(gl.getUniformLocation(program, "u_rectParams"), rectParams);
        gl.uniform4fv(gl.getUniformLocation(program, "u_rectDest"), rectDest);
        gl.uniform4fv(gl.getUniformLocation(program, "u_fisheyeParams"), fisheyeParams);
        
        gl.uniform4f(gl.getUniformLocation(program, "u_crop"), 
            cropX / videoW, cropY / videoH, cropW / videoW, cropH / videoH
        );

        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);


        // 4. Overlay Draw (Top Layer - 2D)
        const ctx = overlay.getContext('2d');
        if (ctx) {
            ctx.clearRect(0, 0, overlay.width, overlay.height);
            
            if (appState === 'COUNTDOWN' && params) {
                const w = overlay.width;
                const h = overlay.height;
                
                ctx.save();
                ctx.strokeStyle = '#3b82f6'; // blue-500
                ctx.lineWidth = 3;
                ctx.setLineDash([8, 6]);
                ctx.shadowColor = 'rgba(0,0,0,0.5)';
                ctx.shadowBlur = 4;

                if (params.type === 'RECT') {
                    const { axis, dstMin, dstMax } = params;
                    if (axis === 'x') {
                        const x1 = dstMin * w;
                        const width = (dstMax - dstMin) * w;
                        ctx.strokeRect(x1, 0, width, h);
                    } else {
                        const y1 = dstMin * h;
                        const height = (dstMax - dstMin) * h;
                        ctx.strokeRect(0, y1, w, height);
                    }

                } else if (params.type === 'FISHEYE') {
                    const { cx, cy, size } = params;
                    const centerX = cx * w;
                    const centerY = cy * h;
                    const radius = Math.min(w, h) * size;
                    
                    ctx.beginPath();
                    ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
                    ctx.stroke();
                }
                ctx.restore();
            }
        }
    }
    requestAnimationFrame(animate);
  }, [appState, activeEffect]);

  useEffect(() => {
    const req = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(req);
  }, [animate]);

  // Updated to be visible on light checkerboard background
  const glassClass = "bg-black/60 backdrop-blur-md border border-white/10 text-white shadow-lg";

  return (
    <div 
      className="relative w-full h-full min-h-screen flex flex-col items-center justify-center p-4 transition-colors duration-300"
    >
      
      {/* Background Video (Hidden but active for WebGL) */}
      <video 
        ref={videoRef} 
        className="absolute opacity-0 pointer-events-none" 
        autoPlay 
        playsInline 
        muted 
      />
      
      {/* Container */}
      <div className="relative z-10 w-full max-w-md aspect-[4/5] bg-black shadow-2xl overflow-hidden rounded-3xl">
        
        {/* WebGL Canvas (Bottom - Video & Effects) */}
        <canvas ref={canvasRef} className="absolute inset-0 w-full h-full object-cover transform scale-x-[-1]" />
        
        {/* Overlay Canvas (Top - UI Guides) */}
        <canvas ref={overlayRef} className="absolute inset-0 w-full h-full object-cover transform scale-x-[-1] pointer-events-none" />
        
        {/* TOP BAR */}
        <div className="absolute top-4 left-4 right-4 flex justify-between items-start z-10 pointer-events-none">
            
            <div className="flex gap-2 pointer-events-auto">
                 {/* Show Back button only if we are in detection mode (and not locked) */}
                 {selectedMode && appState !== 'LOCKED' && (
                    <button 
                        onClick={handleBackToMenu}
                        className={`px-3 py-2 rounded-full text-[10px] font-bold tracking-widest hover:bg-white/20 transition-all flex items-center justify-center ${glassClass}`}
                    >
                        <ChevronLeft className="w-4 h-4" />
                    </button>
                 )}

                 <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-[10px] font-bold tracking-widest transition-all ${glassClass}`}>
                    {isModelLoading ? (
                        <>
                            <Loader2 className="w-3 h-3 animate-spin" />
                            <span>VISION LOADING...</span>
                        </>
                    ) : (
                        <>
                            {/* Status Indicator */}
                             {selectedMode ? (
                                <>
                                    <div className={`w-2 h-2 rounded-full animate-pulse shadow-[0_0_10px_rgba(255,255,255,0.8)] ${activeEffect ? 'bg-green-400' : 'bg-red-400'}`} />
                                    <span>
                                        {appState === 'LOCKED' ? 'EFFECT LOCKED' : 
                                         activeEffect ? (selectedMode === 'RECT' ? 'STRETCH DETECTED' : 'LENS DETECTED') : 
                                         'WAITING FOR GESTURE'}
                                    </span>
                                </>
                             ) : (
                                <span>SELECT MODE</span>
                             )}
                        </>
                    )}
                </div>
            </div>

            {appState === 'LOCKED' && (
                <button 
                    onClick={handleReset}
                    className={`pointer-events-auto px-3 py-1.5 rounded-full text-[10px] font-bold tracking-widest hover:bg-white/20 transition-all flex items-center gap-2 ${glassClass} bg-red-500/20 border-red-400/30`}
                >
                    <Trash2 className="w-3 h-3" />
                    RESET
                </button>
            )}
        </div>

        {/* CENTER OVERLAY: Countdown */}
        {appState === 'COUNTDOWN' && (
            <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                <div className="flex flex-col items-center animate-pulse">
                    <span className="text-[60px] font-black text-white drop-shadow-[0_0_15px_rgba(74,222,128,0.8)] leading-none">
                        {countdown}
                    </span>
                    <span className="text-sm font-bold tracking-[0.5em] text-green-300 uppercase mt-2">
                        {activeEffect === 'RECT' ? 'HOLD STRETCH...' : 'HOLD LENS...'}
                    </span>
                </div>
            </div>
        )}

        {/* BOTTOM INSTRUCTIONS & SELECTION */}
        <div className="absolute bottom-0 inset-x-0 p-8 pointer-events-none flex flex-col items-center justify-end h-1/2">
            
            {/* MODE SELECTION PANEL */}
            {!selectedMode && !isModelLoading && (
                <div className={`flex items-center gap-0 p-0 rounded-2xl overflow-hidden pointer-events-auto ${glassClass} border-white/20`}>
                     <button 
                        onClick={() => setSelectedMode('RECT')}
                        className="flex flex-col items-center gap-3 px-8 py-6 hover:bg-white/10 transition-colors group"
                     >
                         <div className="flex items-center gap-1 opacity-70 group-hover:opacity-100 transition-opacity">
                            <Hand className="w-5 h-5 -scale-x-100" />
                            <ArrowLeftRight className="w-4 h-4" />
                            <Hand className="w-5 h-5" />
                         </div>
                         <span className="text-[10px] font-bold tracking-widest uppercase opacity-70 group-hover:opacity-100">
                             2 Hands Stretch
                         </span>
                     </button>
                     
                     <div className="w-px h-16 bg-white/10 self-center"></div>

                     <button 
                        onClick={() => setSelectedMode('FISHEYE')}
                        className="flex flex-col items-center gap-3 px-8 py-6 hover:bg-white/10 transition-colors group"
                     >
                         <div className="flex items-center gap-1 opacity-70 group-hover:opacity-100 transition-opacity">
                            <ScanEye className="w-5 h-5" />
                            <Hand className="w-5 h-5" />
                         </div>
                         <span className="text-[10px] font-bold tracking-widest uppercase opacity-70 group-hover:opacity-100">
                             Open Palm Lens
                         </span>
                     </button>
                </div>
            )}

            {/* ACTIVE MODE INSTRUCTION */}
            {selectedMode && appState === 'IDLE' && (
                 <div className={`flex flex-col items-center gap-4 p-5 rounded-3xl animate-fade-in ${glassClass}`}>
                     
                     {selectedMode === 'RECT' && (
                         <div className="flex flex-col items-center gap-2 opacity-80">
                             <div className="flex items-center gap-1">
                                <Hand className="w-4 h-4 -scale-x-100" />
                                <MoveHorizontal className="w-3 h-3" />
                                <Hand className="w-4 h-4" />
                             </div>
                             <span className="text-[9px] tracking-wider uppercase">2 Hands Stretch</span>
                         </div>
                     )}

                     {selectedMode === 'FISHEYE' && (
                         <div className="flex flex-col items-center gap-2 opacity-80">
                             <div className="flex items-center gap-1">
                                <ScanEye className="w-4 h-4" />
                                <Hand className="w-4 h-4" />
                             </div>
                             <span className="text-[9px] tracking-wider uppercase">Open Palm Lens</span>
                         </div>
                     )}

                     <div className="w-full h-px bg-white/10" />

                     <p className="text-[10px] font-bold tracking-widest text-white/60 text-center uppercase">
                         Hold gesture 5s to lock
                     </p>
                 </div>
            )}
            
            {/* LOCKED / SNAP BUTTON */}
            {appState === 'LOCKED' && (
                 <button 
                    onClick={handleDownload}
                    className={`pointer-events-auto flex flex-col items-center gap-2 px-6 py-3 rounded-full hover:scale-105 transition-transform ${glassClass}`}
                 >
                    <span className="text-xs font-bold tracking-wide text-white flex items-center gap-2">
                        <Camera className="w-4 h-4" />
                        MOVE & SNAP
                    </span>
                 </button>
            )}
        </div>

      </div>
    </div>
  );
};