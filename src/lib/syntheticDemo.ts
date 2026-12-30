export const DEFAULT_DEMO_ROSTER_CSV = `team,jersey_number,player_name,position
Sno-King Jr. Thunderbirds 14UAA,1,Chloe Lindqvist,G
Sno-King Jr. Thunderbirds 14UAA,4,Maya Chen,D
Sno-King Jr. Thunderbirds 14UAA,7,Ava Kowalski,F
Sno-King Jr. Thunderbirds 14UAA,9,Sofia Ramirez,F
Sno-King Jr. Thunderbirds 14UAA,11,Harper Sullivan,D
Sno-King Jr. Thunderbirds 14UAA,14,Claire Tremblay,F
Sno-King Jr. Thunderbirds 14UAA,16,Zoe Nakamura,F
Sno-King Jr. Thunderbirds 14UAA,18,Nora Bergstrom,D
Sno-King Jr. Thunderbirds 14UAA,19,Elena Rossi,F
Sno-King Jr. Thunderbirds 14UAA,21,Tessa MacLeod,D
Sno-King Jr. Thunderbirds 14UAA,23,Ruby Okafor,F
Sno-King Jr. Thunderbirds 14UAA,27,Sadie Pelletier,F
Sno-King Jr. Thunderbirds 14UAA,31,Brooke Halvorsen,G
Sno-King Jr. Thunderbirds 14UAA,44,Paige Callahan,D
Sno-King Jr. Thunderbirds 14UAA,77,Quinn Johansson,F
Sno-King Jr. Thunderbirds 14UAA,88,Keira Desjardins,F`;

export interface SyntheticDemoOptions {
  photoCount?: number;
  rosterCsv?: string;
}

interface DemoPlayerEntry {
  team: string;
  jerseyNumber: string;
  playerName: string;
  position: string;
}

type SyntheticSceneArchetype =
  | "whole_body_stride"
  | "portrait_closeup"
  | "panning_spray"
  | "goalie_save"
  | "blurry_miss"
  | "back_turned";

interface SyntheticFramePlan {
  index: number;
  burstGroup: number;
  burstSubIndex: number;
  captureTimeMs: number;
  exposureDenom: number;
  player: DemoPlayerEntry;
  archetype: SyntheticSceneArchetype;
}

function parseDemoRosterCsv(csvText: string): DemoPlayerEntry[] {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));

  const players: DemoPlayerEntry[] = [];
  for (let i = 0; i < lines.length; i++) {
    const cols = lines[i]!.split(",").map((c) => c.trim());
    if (cols.length < 3) continue;
    if (
      i === 0 &&
      (cols[1]!.toLowerCase().includes("jersey") ||
        cols[1]!.toLowerCase() === "number")
    ) {
      continue;
    }
    players.push({
      team: cols[0] || "Sno-King Jr. Thunderbirds 14UAA",
      jerseyNumber: cols[1]!,
      playerName: cols[2]!,
      position: cols[3] || "F",
    });
  }

  if (players.length > 0) return players;
  return parseDemoRosterCsv(DEFAULT_DEMO_ROSTER_CSV);
}

function buildFramePlans(
  photoCount: number,
  roster: DemoPlayerEntry[],
): SyntheticFramePlan[] {
  const plans: SyntheticFramePlan[] = [];
  const baseEpochMs = Date.UTC(2026, 10, 21, 18, 15, 0, 0);
  let currentMs = baseEpochMs;
  let burstGroup = 0;

  const archetypes: SyntheticSceneArchetype[] = [
    "whole_body_stride",
    "portrait_closeup",
    "panning_spray",
    "blurry_miss",
    "whole_body_stride",
    "back_turned",
  ];

  let i = 0;
  while (i < photoCount) {
    const remaining = photoCount - i;
    // Group frames into realistic 2-to-3 frame Canon high-speed bursts plus occasional singles
    const burstLen =
      remaining >= 3 && burstGroup % 3 === 0
        ? 3
        : remaining >= 2 && burstGroup % 2 === 0
          ? 2
          : 1;

    const player = roster[burstGroup % roster.length]!;
    const baseArchetype =
      player.position.toUpperCase() === "G" && burstGroup % 2 === 0
        ? "goalie_save"
        : archetypes[burstGroup % archetypes.length]!;

    for (let b = 0; b < burstLen; b++) {
      // Occasionally make the trailing frame of a 3-shot burst slightly out of focus
      const archetype: SyntheticSceneArchetype =
        burstLen === 3 && b === 2 && baseArchetype !== "blurry_miss"
          ? "blurry_miss"
          : baseArchetype;

      const exposureDenom =
        archetype === "panning_spray"
          ? 160
          : archetype === "blurry_miss"
            ? 40
            : 1250;

      plans.push({
        index: i,
        burstGroup,
        burstSubIndex: b,
        captureTimeMs: currentMs,
        exposureDenom,
        player,
        archetype,
      });

      currentMs += 110; // ~9 fps burst spacing (< 450ms burstGapMs)
      i++;
    }

    currentMs += 7400; // 7.4s between plays
    burstGroup++;
  }

  return plans;
}

function formatExifTimestampParts(epochMs: number): {
  dateTimeStr: string;
  subSecStr: string;
} {
  const d = new Date(epochMs);
  const pad2 = (n: number) => String(n).padStart(2, "0");
  const dateTimeStr = `${d.getUTCFullYear()}:${pad2(d.getUTCMonth() + 1)}:${pad2(
    d.getUTCDate(),
  )} ${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:${pad2(
    d.getUTCSeconds(),
  )}`;
  const subSecStr = String(Math.floor((epochMs % 1000) / 10)).padStart(2, "0");
  return { dateTimeStr, subSecStr };
}

/**
 * Build a minimal binary APP1 `Exif\0\0` segment so synthetic demo JPEGs carry
 * authentic Canon camera model, shutter speed, f/2.8, ISO, focal length, and sub-second burst timestamps.
 */
function buildSyntheticExifApp1Segment(plan: SyntheticFramePlan): Uint8Array {
  const { dateTimeStr, subSecStr } = formatExifTimestampParts(
    plan.captureTimeMs,
  );
  const modelBytes = new TextEncoder().encode("Canon EOS R7\0");
  const dateBytes = new TextEncoder().encode(`${dateTimeStr}\0`); // 20 bytes
  const subSecBytes = new TextEncoder().encode(`${subSecStr}\0`); // 3 bytes

  // Layout (Little-Endian TIFF):
  // 0..7: TIFF header ("II", 42, IFD0 @ 8)
  // 8..9: IFD0 count = 3 (Orientation, Model, ExifIFD)
  // 10..45: 3 * 12 bytes
  // 46..49: nextIFD = 0
  // 50..65: Model string (padded to 16 bytes)
  // 66..67: ExifIFD count = 6 (ExposureTime, FNumber, ISO, DateTimeOriginal, FocalLength, SubSecTimeOriginal)
  // 68..139: 6 * 12 bytes
  // 140..143: nextIFD = 0
  // 144..151: ExposureTime rational (1 / denom)
  // 152..159: FNumber rational (28 / 10)
  // 160..179: DateTimeOriginal (20 bytes)
  // 180..187: FocalLength rational (135 / 1)
  const tiffLen = 192;
  const tiff = new ArrayBuffer(tiffLen);
  const view = new DataView(tiff);
  const bytes = new Uint8Array(tiff);

  bytes[0] = 0x49;
  bytes[1] = 0x49;
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);

  const writeEntry = (
    pos: number,
    tag: number,
    type: number,
    count: number,
    valOrOff: number,
  ): void => {
    view.setUint16(pos, tag, true);
    view.setUint16(pos + 2, type, true);
    view.setUint32(pos + 4, count, true);
    if (type === 3 && count === 1) {
      view.setUint16(pos + 8, valOrOff, true);
    } else {
      view.setUint32(pos + 8, valOrOff, true);
    }
  };

  view.setUint16(8, 3, true);
  writeEntry(10, 0x0110, 2, modelBytes.length, 50);
  writeEntry(22, 0x0112, 3, 1, 1);
  writeEntry(34, 0x8769, 4, 1, 66);
  view.setUint32(46, 0, true);
  bytes.set(modelBytes.subarray(0, 16), 50);

  view.setUint16(66, 6, true);
  writeEntry(68, 0x829a, 5, 1, 144);
  writeEntry(80, 0x829d, 5, 1, 152);
  writeEntry(92, 0x8827, 3, 1, 3200);
  writeEntry(104, 0x9003, 2, dateBytes.length, 160);
  writeEntry(116, 0x920a, 5, 1, 180);
  // SubSecTimeOriginal is 3 bytes ("00\0"), fits inline at entry+8!
  view.setUint16(128, 0x9291, true);
  view.setUint16(130, 2, true);
  view.setUint32(132, subSecBytes.length, true);
  bytes.set(subSecBytes.subarray(0, 4), 136);
  view.setUint32(140, 0, true);

  view.setUint32(144, 1, true);
  view.setUint32(148, plan.exposureDenom, true);
  view.setUint32(152, 28, true);
  view.setUint32(156, 10, true);
  bytes.set(dateBytes.subarray(0, 20), 160);
  view.setUint32(180, plan.archetype === "portrait_closeup" ? 200 : 135, true);
  view.setUint32(184, 1, true);

  const payloadLen = 2 + 6 + tiffLen;
  const segment = new Uint8Array(2 + payloadLen);
  const segView = new DataView(segment.buffer);
  segment[0] = 0xff;
  segment[1] = 0xe1;
  segView.setUint16(2, payloadLen, false);
  segment.set([0x45, 0x78, 0x69, 0x66, 0x00, 0x00], 4);
  segment.set(bytes, 10);
  return segment;
}

function injectApp1IntoJpeg(
  jpegBytes: Uint8Array,
  app1Segment: Uint8Array,
): Uint8Array {
  if (jpegBytes.length < 2 || jpegBytes[0] !== 0xff || jpegBytes[1] !== 0xd8) {
    return jpegBytes;
  }
  const out = new Uint8Array(jpegBytes.length + app1Segment.length);
  out[0] = 0xff;
  out[1] = 0xd8;
  out.set(app1Segment, 2);
  out.set(jpegBytes.subarray(2), 2 + app1Segment.length);
  return out;
}

type AnyCanvas2D = OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;

function drawRinkBackground(
  ctx: AnyCanvas2D,
  w: number,
  h: number,
  panningStreaks: boolean,
  shallowBokeh: boolean,
): void {
  // Upper dark arena Bowl
  const standsHeight = shallowBokeh ? Math.round(h * 0.48) : Math.round(h * 0.3);
  ctx.fillStyle = "#1c2333";
  ctx.fillRect(0, 0, w, standsHeight);

  // Crowd / arena light bokeh or panning horizontal streaks
  for (let i = 0; i < 28; i++) {
    const cx = ((i * 97) % w);
    const cy = 14 + ((i * 53) % Math.max(20, standsHeight - 24));
    ctx.fillStyle =
      i % 4 === 0
        ? "rgba(234, 179, 8, 0.35)"
        : i % 3 === 0
          ? "rgba(255, 255, 255, 0.28)"
          : "rgba(96, 165, 250, 0.26)";
    if (panningStreaks) {
      ctx.fillRect(cx - 45, cy, 90, 5);
    } else {
      ctx.beginPath();
      ctx.arc(cx, cy, shallowBokeh ? 18 : 7, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // White dasher boards + blue cap + yellow kickplate
  const boardHeight = shallowBokeh ? Math.round(h * 0.14) : Math.round(h * 0.16);
  const boardTop = standsHeight;
  ctx.fillStyle = "#2563eb";
  ctx.fillRect(0, boardTop, w, 6);
  ctx.fillStyle = "#eef2f7";
  ctx.fillRect(0, boardTop + 6, w, boardHeight - 16);
  ctx.fillStyle = "#eab308";
  ctx.fillRect(0, boardTop + boardHeight - 10, w, 10);

  if (!panningStreaks && !shallowBokeh) {
    // Vertical glass stanchions & dasher ad blocks
    ctx.fillStyle = "rgba(30, 41, 59, 0.35)";
    for (let sx = 120; sx < w; sx += 240) {
      ctx.fillRect(sx, Math.max(0, boardTop - 80), 4, 80);
    }
  } else if (panningStreaks) {
    // Horizontal advertiser stripes (gy >> gx for panning detection!)
    ctx.fillStyle = "rgba(220, 38, 38, 0.55)";
    ctx.fillRect(0, boardTop + Math.round(boardHeight * 0.38), w, 10);
    ctx.fillStyle = "rgba(30, 64, 175, 0.55)";
    ctx.fillRect(0, boardTop + Math.round(boardHeight * 0.58), w, 8);
  }

  // Bright unclipped hockey ice sheet (L ~ 215..236)
  const iceTop = boardTop + boardHeight;
  const iceGrad = ctx.createLinearGradient(0, iceTop, 0, h);
  iceGrad.addColorStop(0, "#dde6f0");
  iceGrad.addColorStop(0.5, "#e6edf5");
  iceGrad.addColorStop(1, "#edf2f8");
  ctx.fillStyle = iceGrad;
  ctx.fillRect(0, iceTop, w, h - iceTop);

  // Subtle blue line & faceoff circle arc on ice
  ctx.fillStyle = "rgba(37, 99, 235, 0.28)";
  ctx.fillRect(0, iceTop + Math.round((h - iceTop) * 0.36), w, 9);
  ctx.strokeStyle = "rgba(220, 38, 38, 0.32)";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.ellipse(
    w * 0.5,
    iceTop + (h - iceTop) * 0.72,
    w * 0.36,
    (h - iceTop) * 0.22,
    0,
    0,
    Math.PI * 2,
  );
  ctx.stroke();
}

function drawIceSprayPlume(
  ctx: AnyCanvas2D,
  originX: number,
  originY: number,
  seed: number,
): void {
  for (let i = 0; i < 140; i++) {
    const t = (i * 37 + seed * 19) % 1000;
    const dx = -((t % 130) + 6);
    const dy = -(((i * 71 + seed * 13) % 78) + 2);
    const sz = (i % 3) + 1.5;
    ctx.fillStyle = i % 2 === 0 ? "#ffffff" : "#cbd5e1";
    ctx.fillRect(originX + dx, originY + dy, sz, sz);
    // Sharp micro-contrast edge next to ice crystal so Laplacian detects spray
    if (i % 3 === 0) {
      ctx.fillStyle = "#94a3b8";
      ctx.fillRect(originX + dx + sz, originY + dy, 1.5, 1.5);
    }
  }
}

function drawHelmetAndFace(
  ctx: AnyCanvas2D,
  cx: number,
  cy: number,
  radius: number,
  facingBack: boolean,
): void {
  // Navy helmet shell
  ctx.fillStyle = "#142850";
  ctx.beginPath();
  ctx.arc(cx, cy, radius, Math.PI * 0.95, Math.PI * 2.05);
  ctx.lineTo(cx + radius, cy + radius * 0.35);
  ctx.lineTo(cx - radius, cy + radius * 0.35);
  ctx.closePath();
  ctx.fill();

  if (facingBack) {
    // Back of helmet + ponytail, no face or eyes visible
    ctx.fillStyle = "#0f1f3d";
    ctx.beginPath();
    ctx.arc(cx, cy + radius * 0.15, radius * 0.88, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#78350f";
    ctx.beginPath();
    ctx.ellipse(
      cx,
      cy + radius * 0.95,
      radius * 0.35,
      radius * 0.55,
      0.15,
      0,
      Math.PI * 2,
    );
    ctx.fill();
    return;
  }

  // Visible face under visor
  ctx.fillStyle = "#f1c29d";
  ctx.beginPath();
  ctx.arc(cx, cy + radius * 0.22, radius * 0.78, 0, Math.PI * 2);
  ctx.fill();

  // Crisp visible eyes + pupils + catchlights
  const eyeOffsetX = radius * 0.3;
  const eyeY = cy + radius * 0.12;
  const eyeR = Math.max(2.5, radius * 0.13);

  for (const dir of [-1, 1]) {
    const ex = cx + dir * eyeOffsetX;
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.ellipse(ex, eyeY, eyeR * 1.35, eyeR * 0.9, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#1e293b";
    ctx.beginPath();
    ctx.arc(ex, eyeY, eyeR * 0.65, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(ex - eyeR * 0.25, eyeY - eyeR * 0.35, Math.max(1.5, eyeR * 0.3), Math.max(1.5, eyeR * 0.3));

    // Eyebrows
    ctx.strokeStyle = "#451a03";
    ctx.lineWidth = Math.max(1.5, radius * 0.07);
    ctx.beginPath();
    ctx.moveTo(ex - eyeR * 1.3, eyeY - eyeR * 1.25);
    ctx.lineTo(ex + eyeR * 1.3, eyeY - eyeR * 1.15);
    ctx.stroke();
  }

  // Nose & determined expression
  ctx.strokeStyle = "#b47b56";
  ctx.lineWidth = Math.max(1.5, radius * 0.06);
  ctx.beginPath();
  ctx.moveTo(cx, eyeY + eyeR * 0.4);
  ctx.lineTo(cx - radius * 0.08, cy + radius * 0.42);
  ctx.lineTo(cx + radius * 0.08, cy + radius * 0.44);
  ctx.stroke();

  ctx.strokeStyle = "#9a3412";
  ctx.beginPath();
  ctx.arc(cx, cy + radius * 0.56, radius * 0.22, 0.15 * Math.PI, 0.85 * Math.PI);
  ctx.stroke();

  // Clear polycarbonate visor highlight + chin strap
  ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
  ctx.lineWidth = Math.max(1.5, radius * 0.07);
  ctx.strokeRect(
    cx - radius * 0.82,
    cy - radius * 0.12,
    radius * 1.64,
    radius * 0.46,
  );
}

function drawSkaterScene(
  ctx: AnyCanvas2D,
  w: number,
  h: number,
  plan: SyntheticFramePlan,
): void {
  const shiftX = (plan.burstSubIndex - 0.5) * 14;
  const panning = plan.archetype === "panning_spray";
  const closeup = plan.archetype === "portrait_closeup";
  const facingBack = plan.archetype === "back_turned";

  drawRinkBackground(ctx, w, h, panning, closeup);

  const cx = w * 0.5 + shiftX;

  if (closeup) {
    // Tight cinematic portrait close-up: shoulders + jersey number + clear helmet/eyes
    const torsoTop = h * 0.54;
    ctx.fillStyle = "#162d59"; // Sno-King Jr. Thunderbirds navy jersey
    ctx.beginPath();
    ctx.roundRect(cx - 175, torsoTop, 350, h - torsoTop + 20, 42);
    ctx.fill();

    // Sno-King kelly-green & white trim stripes
    ctx.fillStyle = "#16a34a";
    ctx.fillRect(cx - 170, torsoTop + 28, 340, 14);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(cx - 170, torsoTop + 46, 340, 10);

    // Bold readable jersey number on front/shoulder
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 92px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(plan.player.jerseyNumber, cx, torsoTop + 145);

    drawHelmetAndFace(ctx, cx, h * 0.34, 86, false);
    return;
  }

  // Whole-body skater / goalie / panning stride
  const leanPx = panning ? 24 : 10;
  const headY = h * 0.24;
  const torsoTop = h * 0.31;
  const torsoH = h * 0.25;
  const hipY = torsoTop + torsoH;
  const skateY = h * 0.84;

  if (panning || plan.archetype === "whole_body_stride" || plan.archetype === "goalie_save") {
    drawIceSprayPlume(ctx, cx - 35, skateY + 8, plan.index + 1);
  }

  // Legs / hockey socks & breezers
  ctx.lineCap = "round";
  ctx.strokeStyle = "#0f172a";
  ctx.lineWidth = plan.archetype === "goalie_save" ? 36 : 22;
  ctx.beginPath();
  ctx.moveTo(cx - 22, hipY);
  ctx.lineTo(cx - 46, skateY - 12);
  ctx.moveTo(cx + 22, hipY);
  ctx.lineTo(cx + 38, skateY - 16);
  ctx.stroke();

  // Skates + steel blades
  ctx.fillStyle = "#111827";
  ctx.fillRect(cx - 60, skateY - 14, 34, 14);
  ctx.fillRect(cx + 24, skateY - 18, 34, 14);
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(cx - 62, skateY, 38, 4);
  ctx.fillRect(cx + 22, skateY - 4, 38, 4);

  // Navy jersey torso
  ctx.fillStyle = "#162d59";
  ctx.beginPath();
  ctx.roundRect(cx - 64 + leanPx * 0.3, torsoTop, 128, torsoH, 20);
  ctx.fill();

  // Sno-King kelly-green & white hem stripes
  ctx.fillStyle = "#16a34a";
  ctx.fillRect(cx - 62 + leanPx * 0.3, torsoTop + torsoH - 26, 124, 9);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(cx - 62 + leanPx * 0.3, torsoTop + torsoH - 15, 124, 6);

  // Crisp jersey number
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 54px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(
    plan.player.jerseyNumber,
    cx + leanPx * 0.3,
    torsoTop + torsoH * 0.46,
  );

  // Arms + gloves + carbon stick + puck
  ctx.strokeStyle = "#162d59";
  ctx.lineWidth = 18;
  ctx.beginPath();
  ctx.moveTo(cx - 58 + leanPx * 0.3, torsoTop + 22);
  ctx.lineTo(cx - 88 + leanPx * 0.5, torsoTop + 86);
  ctx.moveTo(cx + 58 + leanPx * 0.3, torsoTop + 22);
  ctx.lineTo(cx + 82 + leanPx * 0.5, torsoTop + 78);
  ctx.stroke();

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(cx - 88 + leanPx * 0.5, torsoTop + 86);
  ctx.lineTo(cx + 125, skateY + 6);
  ctx.stroke();

  ctx.fillStyle = "#090d16";
  ctx.beginPath();
  ctx.ellipse(cx + 142, skateY + 8, 12, 5, 0, 0, Math.PI * 2);
  ctx.fill();

  drawHelmetAndFace(ctx, cx + leanPx * 0.5, headY, 34, facingBack);
}

function createSyntheticCanvas(
  w: number,
  h: number,
): {
  canvas: OffscreenCanvas | HTMLCanvasElement;
  ctx: AnyCanvas2D;
} | null {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(w, h);
    const ctx = canvas.getContext("2d");
    if (ctx) return { canvas, ctx };
  }
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (ctx) return { canvas, ctx };
  }
  return null;
}

async function canvasToJpegBytes(
  canvas: OffscreenCanvas | HTMLCanvasElement,
): Promise<Uint8Array> {
  let blob: Blob;
  if ("convertToBlob" in canvas && typeof canvas.convertToBlob === "function") {
    blob = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.9 });
  } else {
    const htmlCanvas = canvas as HTMLCanvasElement;
    blob = await new Promise<Blob>((resolve, reject) => {
      htmlCanvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error("toBlob returned null"))),
        "image/jpeg",
        0.9,
      );
    });
  }
  return new Uint8Array(await blob.arrayBuffer());
}

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c ^= bytes[i]!;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; i++) {
    a = (a + bytes[i]!) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/**
 * Pure-TS uncompressed PNG fallback so `generateSyntheticHockeyGame` also works
 * cleanly inside Node unit tests where OffscreenCanvas / DOM Canvas is absent.
 */
function encodeRgbaAsUncompressedPng(
  rgba: Uint8ClampedArray,
  w: number,
  h: number,
): Uint8Array {
  const rowLen = 1 + w * 4;
  const rawData = new Uint8Array(rowLen * h);
  for (let y = 0; y < h; y++) {
    rawData[y * rowLen] = 0;
    rawData.set(rgba.subarray(y * w * 4, (y + 1) * w * 4), y * rowLen + 1);
  }

  const maxBlock = 65535;
  const numBlocks = Math.max(1, Math.ceil(rawData.length / maxBlock));
  const zlibLen = 2 + numBlocks * 5 + rawData.length + 4;
  const zlib = new Uint8Array(zlibLen);
  const zView = new DataView(zlib.buffer);
  zlib[0] = 0x78;
  zlib[1] = 0x01;

  let zPos = 2;
  for (let b = 0; b < numBlocks; b++) {
    const start = b * maxBlock;
    const end = Math.min(rawData.length, start + maxBlock);
    const len = end - start;
    zlib[zPos] = b === numBlocks - 1 ? 0x01 : 0x00;
    zView.setUint16(zPos + 1, len, true);
    zView.setUint16(zPos + 3, (~len) & 0xffff, true);
    zlib.set(rawData.subarray(start, end), zPos + 5);
    zPos += 5 + len;
  }
  zView.setUint32(zPos, adler32(rawData), false);

  const makeChunk = (typeStr: string, payload: Uint8Array): Uint8Array => {
    const chunk = new Uint8Array(12 + payload.length);
    const cv = new DataView(chunk.buffer);
    cv.setUint32(0, payload.length, false);
    for (let i = 0; i < 4; i++) {
      chunk[4 + i] = typeStr.charCodeAt(i);
    }
    chunk.set(payload, 8);
    cv.setUint32(8 + payload.length, crc32(chunk.subarray(4, 8 + payload.length)), false);
    return chunk;
  };

  const ihdr = new Uint8Array(13);
  const iv = new DataView(ihdr.buffer);
  iv.setUint32(0, w, false);
  iv.setUint32(4, h, false);
  ihdr[8] = 8;
  ihdr[9] = 6;

  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const cIhdr = makeChunk("IHDR", ihdr);
  const cIdat = makeChunk("IDAT", zlib);
  const cIend = makeChunk("IEND", new Uint8Array(0));

  const out = new Uint8Array(sig.length + cIhdr.length + cIdat.length + cIend.length);
  let p = 0;
  for (const part of [sig, cIhdr, cIdat, cIend]) {
    out.set(part, p);
    p += part.length;
  }
  return out;
}

function renderNodeFallbackFrame(plan: SyntheticFramePlan): Uint8Array {
  const w = 160;
  const h = 108;
  const rgba = new Uint8ClampedArray(w * h * 4);
  const shift = plan.burstSubIndex * 3;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      // Rink ice in lower 60%, stands/boards in upper 40%
      let r = y < 34 ? 32 : 226;
      let g = y < 34 ? 42 : 234;
      let b = y < 34 ? 62 : 244;

      // Navy jersey skater block in center
      if (x >= 62 + shift && x <= 98 + shift && y >= 28 && y <= 84) {
        r = 22;
        g = 45;
        b = 89;
        if (((x + y) & 3) === 0 && plan.archetype !== "blurry_miss") {
          r = 245;
          g = 245;
          b = 250;
        }
      }
      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 255;
    }
  }

  if (plan.archetype === "blurry_miss") {
    // Genuine 7x7 box blur so blurry frames fail sharpness gate in tests too
    const copy = new Uint8ClampedArray(rgba);
    const rad = 3;
    for (let y = rad; y < h - rad; y++) {
      for (let x = rad; x < w - rad; x++) {
        let sr = 0;
        let sg = 0;
        let sb = 0;
        let cnt = 0;
        for (let dy = -rad; dy <= rad; dy++) {
          for (let dx = -rad; dx <= rad; dx++) {
            const p = ((y + dy) * w + (x + dx)) * 4;
            sr += copy[p]!;
            sg += copy[p + 1]!;
            sb += copy[p + 2]!;
            cnt++;
          }
        }
        const dst = (y * w + x) * 4;
        rgba[dst] = Math.round(sr / cnt);
        rgba[dst + 1] = Math.round(sg / cnt);
        rgba[dst + 2] = Math.round(sb / cnt);
      }
    }
  }

  return encodeRgbaAsUncompressedPng(rgba, w, h);
}

/**
 * Generate a realistic synthetic 14UAA hockey game photo batch (default 48 photos)
 * across high-speed Canon bursts, covering roster jersey numbers, whole-body skaters,
 * close-up helmet/eye portraits, panning action with ice spray, and blurry/back-turned frames.
 */
export async function generateSyntheticHockeyGame(
  options?: SyntheticDemoOptions,
): Promise<File[]> {
  const photoCount = Math.max(1, Math.min(500, options?.photoCount ?? 48));
  const roster = parseDemoRosterCsv(options?.rosterCsv ?? DEFAULT_DEMO_ROSTER_CSV);
  const plans = buildFramePlans(photoCount, roster);

  const width = 960;
  const height = 640;
  const mainSurface = createSyntheticCanvas(width, height);
  const scratchSurface = mainSurface ? createSyntheticCanvas(width, height) : null;

  const files: File[] = [];

  for (const plan of plans) {
    const seqNum = String(1001 + plan.index).padStart(4, "0");

    if (mainSurface && scratchSurface) {
      const { canvas, ctx } = mainSurface;
      ctx.clearRect(0, 0, width, height);

      if (plan.archetype === "blurry_miss") {
        // Draw sharp onto scratch, then blur via downscale-upscale + filter + multi-offset ghosting
        scratchSurface.ctx.clearRect(0, 0, width, height);
        drawSkaterScene(scratchSurface.ctx, width, height, plan);

        if ("filter" in ctx) {
          ctx.filter = "blur(9px)";
        }
        ctx.globalAlpha = 1;
        ctx.drawImage(scratchSurface.canvas, 0, 0);

        // Multi-offset motion smear ensures true blur even if canvas filter is ignored
        ctx.globalAlpha = 0.35;
        for (const [ox, oy] of [
          [-10, -4],
          [-5, -2],
          [5, 2],
          [10, 4],
        ] as const) {
          ctx.drawImage(scratchSurface.canvas, ox, oy);
        }
        ctx.globalAlpha = 1;
        if ("filter" in ctx) {
          ctx.filter = "none";
        }
      } else {
        drawSkaterScene(ctx, width, height, plan);
      }

      const rawJpeg = await canvasToJpegBytes(canvas);
      const app1 = buildSyntheticExifApp1Segment(plan);
      const taggedJpeg = injectApp1IntoJpeg(rawJpeg, app1);

      const fileName = `IMG_${seqNum}.JPG`;
      files.push(
        new File([taggedJpeg.buffer as ArrayBuffer], fileName, {
          type: "image/jpeg",
          lastModified: plan.captureTimeMs,
        }),
      );
    } else {
      const pngBytes = renderNodeFallbackFrame(plan);
      const fileName = `IMG_${seqNum}.PNG`;
      files.push(
        new File([pngBytes.buffer as ArrayBuffer], fileName, {
          type: "image/png",
          lastModified: plan.captureTimeMs,
        }),
      );
    }
  }

  return files;
}
