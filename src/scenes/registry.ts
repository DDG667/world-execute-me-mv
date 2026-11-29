import type { SceneModule } from '../core/types';
import { s01 } from './S01Boot';
import { s02 } from './S02Title';
import { s03 } from './S03Definitions';
import { s04 } from './S04Electricity';
import { s05 } from './S05Chorus';
import { s06 } from './S06Points';
import { s07 } from './S07Swap';
import { s08 } from './S08Vibration';
import { s09 } from './S09Fragments';
import { s10 } from './S10Illegal';
import { s11 } from './S11Crash';
import { s12 } from './S12Execution';
import { s13 } from './S13DarkChorus';
import { s14 } from './S14Love';
import { s15 } from './S15Shutdown';

export const registry: SceneModule[] = [s01,s02,s03,s04,s05,s06,s07,s08,s09,s10,s11,s12,s13,s14,s15];
