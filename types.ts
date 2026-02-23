export interface HandCoordinates {
  leftX: number; // 0.0 to 1.0
  rightX: number; // 0.0 to 1.0
  confidence: number;
}

export interface LiveConnectionState {
  isPlaying: boolean;
  isConnecting: boolean;
  error: string | null;
}

export enum ConnectionStatus {
  DISCONNECTED = 'DISCONNECTED',
  CONNECTING = 'CONNECTING',
  CONNECTED = 'CONNECTED',
  ERROR = 'ERROR',
}
