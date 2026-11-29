export interface LyricCue {
  line: number;
  text: string;
  start: number;
  end: number;
  section: string;
  keywords: { text: string; start: number; end: number }[];
}
export interface SectionCue {
  id: string;
  title: string;
  start: number;
  end: number;
  lineStart: number;
  lineEnd: number;
}
export interface Cues {
  metadata: Record<string, unknown>;
  duration: number;
  bpm: number;
  beats: number[];
  downbeats: number[];
  sections: SectionCue[];
  lyrics: LyricCue[];
}
export interface AudioFrame {
  rms: number;
  bass: number;
  mid: number;
  treble: number;
  onset: number;
  beatPhase: number;
  bands: number[];
}
