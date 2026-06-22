'use strict';

// ============================================================
// CONSTANTS & BLOCK DEFINITIONS
// ============================================================

const CHUNK_SIZE = 16;
const CHUNK_HEIGHT = 128;
const SEA_LEVEL = 42;
const RENDER_DISTANCE = 6;
const FOG_NEAR = (RENDER_DISTANCE - 2) * CHUNK_SIZE;
const FOG_FAR = (RENDER_DISTANCE + 1) * CHUNK_SIZE;
const WORLD_SEED = (Math.random() * 2147483647) | 0;

const BLOCK = {
    AIR: 0, GRASS: 1, DIRT: 2, STONE: 3, SAND: 4, GRAVEL: 5,
    OAK_LOG: 6, OAK_LEAVES: 7, OAK_PLANKS: 8, COBBLESTONE: 9,
    BEDROCK: 10, COAL_ORE: 11, IRON_ORE: 12, GOLD_ORE: 13,
    DIAMOND_ORE: 14, WATER: 15, GLASS: 16, CRAFTING_TABLE: 17,
    FURNACE: 18, SNOW: 19, CLAY: 20, SANDSTONE: 21, BRICK: 22,
    BOOKSHELF: 23, SNOW_GRASS: 24
};

const BLOCK_NAMES = {
    0:'Air',1:'Grass',2:'Dirt',3:'Stone',4:'Sand',5:'Gravel',
    6:'Oak Log',7:'Oak Leaves',8:'Oak Planks',9:'Cobblestone',
    10:'Bedrock',11:'Coal Ore',12:'Iron Ore',13:'Gold Ore',
    14:'Diamond Ore',15:'Water',16:'Glass',17:'Crafting Table',
    18:'Furnace',19:'Snow',20:'Clay',21:'Sandstone',22:'Brick',
    23:'Bookshelf',24:'Snowy Grass'
};

// Texture indices: [top, side, bottom]
const BLOCK_TEXTURES = {
    [BLOCK.GRASS]:          [0, 1, 2],
    [BLOCK.DIRT]:           [2, 2, 2],
    [BLOCK.STONE]:          [3, 3, 3],
    [BLOCK.SAND]:           [4, 4, 4],
    [BLOCK.GRAVEL]:         [5, 5, 5],
    [BLOCK.OAK_LOG]:        [7, 6, 7],
    [BLOCK.OAK_LEAVES]:     [8, 8, 8],
    [BLOCK.OAK_PLANKS]:     [9, 9, 9],
    [BLOCK.COBBLESTONE]:    [10, 10, 10],
    [BLOCK.BEDROCK]:        [11, 11, 11],
    [BLOCK.COAL_ORE]:       [12, 12, 12],
    [BLOCK.IRON_ORE]:       [13, 13, 13],
    [BLOCK.GOLD_ORE]:       [14, 14, 14],
    [BLOCK.DIAMOND_ORE]:    [15, 15, 15],
    [BLOCK.WATER]:          [16, 16, 16],
    [BLOCK.GLASS]:          [17, 17, 17],
    [BLOCK.CRAFTING_TABLE]: [18, 19, 9],
    [BLOCK.FURNACE]:        [20, 21, 3],
    [BLOCK.SNOW]:           [22, 22, 22],
    [BLOCK.CLAY]:           [23, 23, 23],
    [BLOCK.SANDSTONE]:      [24, 25, 24],
    [BLOCK.BRICK]:          [26, 26, 26],
    [BLOCK.BOOKSHELF]:      [9, 27, 9],
    [BLOCK.SNOW_GRASS]:     [22, 28, 2],
};

function isSolid(b) { return b !== BLOCK.AIR && b !== BLOCK.WATER; }
function isTransparent(b) { return b === BLOCK.AIR || b === BLOCK.WATER || b === BLOCK.GLASS || b === BLOCK.OAK_LEAVES; }
function isWater(b) { return b === BLOCK.WATER; }

// Texture atlas layout: 16 columns, rows as needed
const ATLAS_COLS = 16;
const TEX_SIZE = 16;

// ============================================================
// SIMPLEX NOISE
// ============================================================

class SimplexNoise {
    constructor(seed = 0) {
        this.grad3 = new Float32Array([
            1,1,0, -1,1,0, 1,-1,0, -1,-1,0,
            1,0,1, -1,0,1, 1,0,-1, -1,0,-1,
            0,1,1, 0,-1,1, 0,1,-1, 0,-1,-1
        ]);
        const p = new Uint8Array(256);
        for (let i = 0; i < 256; i++) p[i] = i;
        let s = seed & 0x7fffffff;
        if (s === 0) s = 1;
        for (let i = 255; i > 0; i--) {
            s = (s * 16807) % 2147483647;
            const j = s % (i + 1);
            const tmp = p[i]; p[i] = p[j]; p[j] = tmp;
        }
        this.perm = new Uint8Array(512);
        this.permMod12 = new Uint8Array(512);
        for (let i = 0; i < 512; i++) {
            this.perm[i] = p[i & 255];
            this.permMod12[i] = this.perm[i] % 12;
        }
    }

    dot2(g, x, y) { return this.grad3[g*3]*x + this.grad3[g*3+1]*y; }
    dot3(g, x, y, z) { return this.grad3[g*3]*x + this.grad3[g*3+1]*y + this.grad3[g*3+2]*z; }

    noise2D(xin, yin) {
        const F2 = 0.5 * (Math.sqrt(3.0) - 1.0);
        const G2 = (3.0 - Math.sqrt(3.0)) / 6.0;
        const s = (xin + yin) * F2;
        const i = Math.floor(xin + s);
        const j = Math.floor(yin + s);
        const t = (i + j) * G2;
        const X0 = i - t, Y0 = j - t;
        const x0 = xin - X0, y0 = yin - Y0;
        let i1, j1;
        if (x0 > y0) { i1 = 1; j1 = 0; } else { i1 = 0; j1 = 1; }
        const x1 = x0 - i1 + G2, y1 = y0 - j1 + G2;
        const x2 = x0 - 1.0 + 2.0 * G2, y2 = y0 - 1.0 + 2.0 * G2;
        const ii = i & 255, jj = j & 255;
        let n0 = 0, n1 = 0, n2 = 0;
        let t0 = 0.5 - x0*x0 - y0*y0;
        if (t0 >= 0) { const gi = this.permMod12[ii + this.perm[jj]]; t0 *= t0; n0 = t0 * t0 * this.dot2(gi, x0, y0); }
        let t1 = 0.5 - x1*x1 - y1*y1;
        if (t1 >= 0) { const gi = this.permMod12[ii + i1 + this.perm[jj + j1]]; t1 *= t1; n1 = t1 * t1 * this.dot2(gi, x1, y1); }
        let t2 = 0.5 - x2*x2 - y2*y2;
        if (t2 >= 0) { const gi = this.permMod12[ii + 1 + this.perm[jj + 1]]; t2 *= t2; n2 = t2 * t2 * this.dot2(gi, x2, y2); }
        return 70.0 * (n0 + n1 + n2);
    }

    noise3D(xin, yin, zin) {
        const F3 = 1.0/3.0, G3 = 1.0/6.0;
        const s = (xin+yin+zin)*F3;
        const i = Math.floor(xin+s), j = Math.floor(yin+s), k = Math.floor(zin+s);
        const t = (i+j+k)*G3;
        const X0=i-t, Y0=j-t, Z0=k-t;
        const x0=xin-X0, y0=yin-Y0, z0=zin-Z0;
        let i1,j1,k1,i2,j2,k2;
        if(x0>=y0){if(y0>=z0){i1=1;j1=0;k1=0;i2=1;j2=1;k2=0;}
        else if(x0>=z0){i1=1;j1=0;k1=0;i2=1;j2=0;k2=1;}
        else{i1=0;j1=0;k1=1;i2=1;j2=0;k2=1;}}
        else{if(y0<z0){i1=0;j1=0;k1=1;i2=0;j2=1;k2=1;}
        else if(x0<z0){i1=0;j1=1;k1=0;i2=0;j2=1;k2=1;}
        else{i1=0;j1=1;k1=0;i2=1;j2=1;k2=0;}}
        const x1=x0-i1+G3,y1=y0-j1+G3,z1=z0-k1+G3;
        const x2=x0-i2+2*G3,y2=y0-j2+2*G3,z2=z0-k2+2*G3;
        const x3=x0-1+3*G3,y3=y0-1+3*G3,z3=z0-1+3*G3;
        const ii=i&255,jj=j&255,kk=k&255;
        let n0=0,n1=0,n2=0,n3=0;
        let t0=0.6-x0*x0-y0*y0-z0*z0;
        if(t0>=0){const gi=this.permMod12[ii+this.perm[jj+this.perm[kk]]];t0*=t0;n0=t0*t0*this.dot3(gi,x0,y0,z0);}
        let t1=0.6-x1*x1-y1*y1-z1*z1;
        if(t1>=0){const gi=this.permMod12[ii+i1+this.perm[jj+j1+this.perm[kk+k1]]];t1*=t1;n1=t1*t1*this.dot3(gi,x1,y1,z1);}
        let t2=0.6-x2*x2-y2*y2-z2*z2;
        if(t2>=0){const gi=this.permMod12[ii+i2+this.perm[jj+j2+this.perm[kk+k2]]];t2*=t2;n2=t2*t2*this.dot3(gi,x2,y2,z2);}
        let t3=0.6-x3*x3-y3*y3-z3*z3;
        if(t3>=0){const gi=this.permMod12[ii+1+this.perm[jj+1+this.perm[kk+1]]];t3*=t3;n3=t3*t3*this.dot3(gi,x3,y3,z3);}
        return 32*(n0+n1+n2+n3);
    }
}

// ============================================================
// FRACTAL NOISE HELPERS
// ============================================================

function fbm2D(noise, x, y, octaves, lacunarity, gain) {
    let sum = 0, amp = 1, freq = 1, max = 0;
    for (let i = 0; i < octaves; i++) {
        sum += noise.noise2D(x * freq, y * freq) * amp;
        max += amp;
        amp *= gain;
        freq *= lacunarity;
    }
    return sum / max;
}

// ============================================================
// PROCEDURAL TEXTURE ATLAS
// ============================================================

function createTextureAtlas() {
    const texCount = 29;
    const rows = Math.ceil(texCount / ATLAS_COLS);
    const atlasW = ATLAS_COLS * TEX_SIZE;
    const atlasH = rows * TEX_SIZE;
    const canvas = document.createElement('canvas');
    canvas.width = atlasW;
    canvas.height = atlasH;
    const ctx = canvas.getContext('2d');

    let seed = 12345;
    const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };

    function drawTexture(index, drawFn) {
        const col = index % ATLAS_COLS;
        const row = Math.floor(index / ATLAS_COLS);
        const ox = col * TEX_SIZE, oy = row * TEX_SIZE;
        ctx.save();
        ctx.translate(ox, oy);
        drawFn(ctx, rand);
        ctx.restore();
    }

    function drawPixelNoise(ctx, rand, baseR, baseG, baseB, variance, noiseScale) {
        for (let y = 0; y < TEX_SIZE; y++) {
            for (let x = 0; x < TEX_SIZE; x++) {
                const v = (rand() - 0.5) * variance;
                const r = Math.max(0, Math.min(255, baseR + v * noiseScale));
                const g = Math.max(0, Math.min(255, baseG + v * noiseScale * 0.8));
                const b = Math.max(0, Math.min(255, baseB + v * noiseScale * 0.6));
                ctx.fillStyle = `rgb(${r|0},${g|0},${b|0})`;
                ctx.fillRect(x, y, 1, 1);
            }
        }
    }

    // 0: Grass top
    drawTexture(0, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 95, 159, 53, 1, 40);
        for (let i = 0; i < 20; i++) {
            const x = (rand() * TEX_SIZE)|0, y = (rand() * TEX_SIZE)|0;
            const r = 70 + rand()*30, g = 130 + rand()*30, b = 30 + rand()*20;
            ctx.fillStyle = `rgb(${r|0},${g|0},${b|0})`;
            ctx.fillRect(x, y, 1, 1);
        }
    });

    // 1: Grass side
    drawTexture(1, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 134, 96, 67, 1, 35);
        for (let x = 0; x < TEX_SIZE; x++) {
            const h = 3 + ((rand()*2)|0);
            for (let y = 0; y < h; y++) {
                const v = rand()*30;
                ctx.fillStyle = `rgb(${(85+v)|0},${(150+v)|0},${(40+v)|0})`;
                ctx.fillRect(x, y, 1, 1);
            }
        }
    });

    // 2: Dirt
    drawTexture(2, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 134, 96, 67, 1, 35);
        for (let i = 0; i < 8; i++) {
            const x = (rand()*TEX_SIZE)|0, y = (rand()*TEX_SIZE)|0;
            ctx.fillStyle = `rgb(100,72,50)`;
            ctx.fillRect(x, y, 2, 2);
        }
    });

    // 3: Stone
    drawTexture(3, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 125, 125, 125, 1, 30);
        for (let i = 0; i < 12; i++) {
            const x = (rand()*TEX_SIZE)|0, y = (rand()*TEX_SIZE)|0;
            const d = 90 + rand()*20;
            ctx.fillStyle = `rgb(${d|0},${d|0},${d|0})`;
            ctx.fillRect(x, y, 2, 2);
        }
    });

    // 4: Sand
    drawTexture(4, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 219, 207, 163, 1, 25);
    });

    // 5: Gravel
    drawTexture(5, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 136, 126, 126, 1, 40);
        for (let i = 0; i < 15; i++) {
            const x = (rand()*TEX_SIZE)|0, y = (rand()*TEX_SIZE)|0;
            const v = rand()*50;
            ctx.fillStyle = `rgb(${(110+v)|0},${(100+v)|0},${(100+v)|0})`;
            ctx.fillRect(x, y, 2, 2);
        }
    });

    // 6: Oak log side (bark)
    drawTexture(6, (ctx, rand) => {
        for (let y = 0; y < TEX_SIZE; y++) {
            for (let x = 0; x < TEX_SIZE; x++) {
                const bark = 80 + Math.sin(y*0.6)*15 + rand()*15;
                ctx.fillStyle = `rgb(${(bark*0.8)|0},${(bark*0.55)|0},${(bark*0.3)|0})`;
                ctx.fillRect(x, y, 1, 1);
            }
        }
        for (let i = 0; i < 4; i++) {
            const x = 3 + rand()*10;
            for (let y = 0; y < TEX_SIZE; y++) {
                if (rand() > 0.3) {
                    ctx.fillStyle = 'rgba(60,40,20,0.5)';
                    ctx.fillRect(x, y, 1, 1);
                }
            }
        }
    });

    // 7: Oak log top (rings)
    drawTexture(7, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 157, 128, 79, 1, 20);
        const cxc = 8, cyc = 8;
        for (let y = 0; y < TEX_SIZE; y++) {
            for (let x = 0; x < TEX_SIZE; x++) {
                const dist = Math.sqrt((x-cxc)**2 + (y-cyc)**2);
                if (dist < 6) {
                    const ring = Math.sin(dist * 2.5) * 0.3;
                    const r = 130 + ring * 40;
                    const g = 100 + ring * 30;
                    const b = 60 + ring * 20;
                    ctx.fillStyle = `rgb(${r|0},${g|0},${b|0})`;
                    ctx.fillRect(x, y, 1, 1);
                }
            }
        }
    });

    // 8: Oak leaves
    drawTexture(8, (ctx, rand) => {
        for (let y = 0; y < TEX_SIZE; y++) {
            for (let x = 0; x < TEX_SIZE; x++) {
                const v = rand();
                if (v < 0.15) {
                    // transparent holes - draw a dark green instead (canvas doesn't do alpha well here)
                    ctx.fillStyle = `rgb(30,80,30)`;
                } else {
                    const shade = 50 + rand()*40;
                    ctx.fillStyle = `rgb(${shade|0},${(140+rand()*40)|0},${(shade*0.5)|0})`;
                }
                ctx.fillRect(x, y, 1, 1);
            }
        }
    });

    // 9: Oak planks
    drawTexture(9, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 188, 152, 98, 1, 20);
        for (let y = 0; y < TEX_SIZE; y++) {
            if (y % 4 === 0) {
                for (let x = 0; x < TEX_SIZE; x++) {
                    const v = 150 + rand()*20;
                    ctx.fillStyle = `rgb(${v|0},${(v*0.8)|0},${(v*0.55)|0})`;
                    ctx.fillRect(x, y, 1, 1);
                }
            }
        }
    });

    // 10: Cobblestone
    drawTexture(10, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 120, 120, 120, 1, 35);
        for (let i = 0; i < 20; i++) {
            const x = (rand()*14)|0, y = (rand()*14)|0;
            const v = 90+rand()*40;
            ctx.fillStyle = `rgb(${v|0},${v|0},${v|0})`;
            ctx.fillRect(x, y, 3, 3);
        }
        ctx.fillStyle = 'rgb(100,100,100)';
        for (let i = 0; i < 5; i++) {
            ctx.fillRect(0, (rand()*16)|0, 16, 1);
            ctx.fillRect((rand()*16)|0, 0, 1, 16);
        }
    });

    // 11: Bedrock
    drawTexture(11, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 55, 55, 55, 1, 50);
        for (let i = 0; i < 25; i++) {
            const x = (rand()*TEX_SIZE)|0, y = (rand()*TEX_SIZE)|0;
            const v = 30+rand()*30;
            ctx.fillStyle = `rgb(${v|0},${v|0},${v|0})`;
            ctx.fillRect(x, y, 2, 2);
        }
    });

    // 12: Coal ore
    drawTexture(12, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 125, 125, 125, 1, 30);
        for (let i = 0; i < 4; i++) {
            const x = 2 + (rand()*11)|0, y = 2 + (rand()*11)|0;
            ctx.fillStyle = `rgb(${(20+rand()*20)|0},${(20+rand()*15)|0},${(20+rand()*15)|0})`;
            ctx.fillRect(x, y, 2, 2);
        }
    });

    // 13: Iron ore
    drawTexture(13, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 125, 125, 125, 1, 30);
        for (let i = 0; i < 4; i++) {
            const x = 2 + (rand()*11)|0, y = 2 + (rand()*11)|0;
            ctx.fillStyle = `rgb(${(180+rand()*30)|0},${(150+rand()*20)|0},${(130+rand()*15)|0})`;
            ctx.fillRect(x, y, 2, 2);
        }
    });

    // 14: Gold ore
    drawTexture(14, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 125, 125, 125, 1, 30);
        for (let i = 0; i < 3; i++) {
            const x = 2 + (rand()*11)|0, y = 2 + (rand()*11)|0;
            ctx.fillStyle = `rgb(${(230+rand()*25)|0},${(200+rand()*30)|0},${(50+rand()*40)|0})`;
            ctx.fillRect(x, y, 2, 2);
        }
    });

    // 15: Diamond ore
    drawTexture(15, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 125, 125, 125, 1, 30);
        for (let i = 0; i < 3; i++) {
            const x = 2 + (rand()*11)|0, y = 2 + (rand()*11)|0;
            ctx.fillStyle = `rgb(${(80+rand()*40)|0},${(220+rand()*30)|0},${(230+rand()*25)|0})`;
            ctx.fillRect(x, y, 2, 2);
        }
    });

    // 16: Water
    drawTexture(16, (ctx, rand) => {
        for (let y = 0; y < TEX_SIZE; y++) {
            for (let x = 0; x < TEX_SIZE; x++) {
                ctx.fillStyle = `rgb(${(30+rand()*20)|0},${(50+rand()*30)|0},${(180+rand()*40)|0})`;
                ctx.fillRect(x, y, 1, 1);
            }
        }
    });

    // 17: Glass
    drawTexture(17, (ctx, rand) => {
        ctx.fillStyle = 'rgba(200, 220, 255, 0.3)';
        ctx.fillRect(0, 0, TEX_SIZE, TEX_SIZE);
        ctx.fillStyle = 'rgba(180, 200, 240, 0.5)';
        ctx.fillRect(0, 0, TEX_SIZE, 1);
        ctx.fillRect(0, 0, 1, TEX_SIZE);
        ctx.fillRect(0, TEX_SIZE-1, TEX_SIZE, 1);
        ctx.fillRect(TEX_SIZE-1, 0, 1, TEX_SIZE);
        ctx.fillStyle = 'rgba(255, 255, 255, 0.3)';
        ctx.fillRect(1, 1, 3, 3);
    });

    // 18: Crafting table top
    drawTexture(18, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 170, 130, 80, 1, 15);
        ctx.strokeStyle = 'rgb(100,70,40)';
        ctx.lineWidth = 1;
        ctx.strokeRect(3, 3, 10, 10);
        ctx.strokeRect(5, 5, 6, 6);
    });

    // 19: Crafting table side
    drawTexture(19, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 170, 130, 80, 1, 15);
        ctx.fillStyle = 'rgb(100,70,40)';
        ctx.fillRect(4, 8, 2, 6);
        ctx.fillRect(10, 4, 2, 6);
        ctx.fillRect(3, 6, 4, 2);
    });

    // 20: Furnace front
    drawTexture(20, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 130, 130, 130, 1, 25);
        ctx.fillStyle = 'rgb(30,30,30)';
        ctx.fillRect(4, 5, 8, 9);
        ctx.fillStyle = 'rgb(60,40,20)';
        ctx.fillRect(5, 10, 6, 3);
    });

    // 21: Furnace side
    drawTexture(21, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 130, 130, 130, 1, 25);
    });

    // 22: Snow
    drawTexture(22, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 240, 245, 250, 1, 12);
    });

    // 23: Clay
    drawTexture(23, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 160, 170, 180, 1, 20);
    });

    // 24: Sandstone top
    drawTexture(24, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 210, 195, 150, 1, 15);
    });

    // 25: Sandstone side
    drawTexture(25, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 200, 185, 140, 1, 18);
        ctx.fillStyle = 'rgb(180,165,120)';
        ctx.fillRect(0, 4, 16, 1);
        ctx.fillRect(0, 11, 16, 1);
    });

    // 26: Brick
    drawTexture(26, (ctx, rand) => {
        ctx.fillStyle = 'rgb(160,155,150)';
        ctx.fillRect(0, 0, TEX_SIZE, TEX_SIZE);
        const brickColor = () => `rgb(${(160+rand()*30)|0},${(80+rand()*20)|0},${(60+rand()*15)|0})`;
        for (let row = 0; row < 4; row++) {
            const y = row * 4;
            const offset = row % 2 === 0 ? 0 : 5;
            for (let col = 0; col < 3; col++) {
                const x = offset + col * 6 - 1;
                ctx.fillStyle = brickColor();
                ctx.fillRect(x, y, 5, 3);
            }
        }
    });

    // 27: Bookshelf
    drawTexture(27, (ctx, rand) => {
        for (let x = 0; x < TEX_SIZE; x++) {
            for (let y = 0; y < TEX_SIZE; y++) {
                if (x < 2 || x > 13 || y < 2 || y > 13) {
                    ctx.fillStyle = `rgb(${(170+rand()*20)|0},${(130+rand()*15)|0},${(80+rand()*10)|0})`;
                    ctx.fillRect(x, y, 1, 1);
                }
            }
        }
        const bookColors = ['rgb(150,40,40)','rgb(40,40,150)','rgb(40,120,40)','rgb(150,120,40)','rgb(100,40,120)'];
        for (let i = 0; i < 5; i++) {
            const x = 2 + i * 2.4;
            ctx.fillStyle = bookColors[i];
            ctx.fillRect(x|0, 2, 2, 12);
        }
    });

    // 28: Snowy grass side
    drawTexture(28, (ctx, rand) => {
        drawPixelNoise(ctx, rand, 134, 96, 67, 1, 35);
        for (let x = 0; x < TEX_SIZE; x++) {
            const h = 4 + ((rand()*2)|0);
            for (let y = 0; y < h; y++) {
                const v = rand()*8;
                ctx.fillStyle = `rgb(${(235+v)|0},${(240+v)|0},${(245+v)|0})`;
                ctx.fillRect(x, y, 1, 1);
            }
        }
    });

    return { canvas, rows };
}

// ============================================================
// WORLD & CHUNK SYSTEM
// ============================================================

class Chunk {
    constructor(cx, cz) {
        this.cx = cx;
        this.cz = cz;
        this.blocks = new Uint8Array(CHUNK_SIZE * CHUNK_HEIGHT * CHUNK_SIZE);
        this.solidMesh = null;
        this.waterMesh = null;
        this.dirty = true;
        this.generated = false;
    }

    getIndex(x, y, z) {
        return (y * CHUNK_SIZE + z) * CHUNK_SIZE + x;
    }

    getBlock(x, y, z) {
        if (x < 0 || x >= CHUNK_SIZE || y < 0 || y >= CHUNK_HEIGHT || z < 0 || z >= CHUNK_SIZE) return BLOCK.AIR;
        return this.blocks[this.getIndex(x, y, z)];
    }

    setBlock(x, y, z, type) {
        if (x < 0 || x >= CHUNK_SIZE || y < 0 || y >= CHUNK_HEIGHT || z < 0 || z >= CHUNK_SIZE) return;
        this.blocks[this.getIndex(x, y, z)] = type;
        this.dirty = true;
    }
}

class World {
    constructor(seed) {
        this.seed = seed;
        this.noise = new SimplexNoise(seed);
        this.noise2 = new SimplexNoise(seed + 1000);
        this.noise3 = new SimplexNoise(seed + 2000);
        this.chunks = new Map();
    }

    chunkKey(cx, cz) { return `${cx},${cz}`; }

    getChunk(cx, cz) {
        return this.chunks.get(this.chunkKey(cx, cz));
    }

    getBlock(wx, wy, wz) {
        if (wy < 0 || wy >= CHUNK_HEIGHT) return BLOCK.AIR;
        const cx = Math.floor(wx / CHUNK_SIZE);
        const cz = Math.floor(wz / CHUNK_SIZE);
        const chunk = this.getChunk(cx, cz);
        if (!chunk || !chunk.generated) return BLOCK.AIR; // Return AIR for unloaded chunks to avoid false collisions
        const lx = ((wx % CHUNK_SIZE) + CHUNK_SIZE) % CHUNK_SIZE;
        const lz = ((wz % CHUNK_SIZE) + CHUNK_SIZE) % CHUNK_SIZE;
        return chunk.getBlock(lx, wy, lz);
    }

    setBlock(wx, wy, wz, type) {
        if (wy < 0 || wy >= CHUNK_HEIGHT) return;
        const cx = Math.floor(wx / CHUNK_SIZE);
        const cz = Math.floor(wz / CHUNK_SIZE);
        const chunk = this.getChunk(cx, cz);
        if (!chunk) return;
        const lx = ((wx % CHUNK_SIZE) + CHUNK_SIZE) % CHUNK_SIZE;
        const lz = ((wz % CHUNK_SIZE) + CHUNK_SIZE) % CHUNK_SIZE;
        chunk.setBlock(lx, wy, lz, type);
        if (lx === 0) this._markDirty(cx - 1, cz);
        if (lx === CHUNK_SIZE - 1) this._markDirty(cx + 1, cz);
        if (lz === 0) this._markDirty(cx, cz - 1);
        if (lz === CHUNK_SIZE - 1) this._markDirty(cx, cz + 1);
    }

    _markDirty(cx, cz) {
        const c = this.getChunk(cx, cz);
        if (c) c.dirty = true;
    }

    getHeight(wx, wz) {
        const n = this.noise;
        const baseHeight = SEA_LEVEL;
        const h1 = fbm2D(n, wx * 0.005, wz * 0.005, 4, 2.0, 0.5) * 30;
        const h2 = fbm2D(n, wx * 0.02, wz * 0.02, 3, 2.0, 0.5) * 8;
        const h3 = fbm2D(n, wx * 0.1, wz * 0.1, 2, 2.0, 0.5) * 2;
        const mountains = Math.max(0, fbm2D(n, wx * 0.003, wz * 0.003, 3, 2.0, 0.5)) * 25;
        return Math.floor(baseHeight + h1 + h2 + h3 + mountains);
    }

    getTemperature(wx, wz) {
        return fbm2D(this.noise2, wx * 0.001, wz * 0.001, 2, 2.0, 0.5);
    }

    generateChunk(cx, cz) {
        const chunk = this.getChunk(cx, cz);
        if (!chunk || chunk.generated) return chunk || null;

        const n = this.noise;
        const n3 = this.noise3;

        for (let lx = 0; lx < CHUNK_SIZE; lx++) {
            for (let lz = 0; lz < CHUNK_SIZE; lz++) {
                const wx = cx * CHUNK_SIZE + lx;
                const wz = cz * CHUNK_SIZE + lz;
                const height = this.getHeight(wx, wz);
                const temp = this.getTemperature(wx, wz);

                for (let y = 0; y <= Math.max(height, SEA_LEVEL); y++) {
                    let block = BLOCK.AIR;

                    if (y === 0) {
                        block = BLOCK.BEDROCK;
                    } else if (y < height - 4) {
                        block = BLOCK.STONE;
                        const oreNoise = n3.noise3D(wx * 0.1, y * 0.1, wz * 0.1);
                        const oreNoise2 = n3.noise3D(wx * 0.15, y * 0.15, wz * 0.15);
                        if (y < 16 && oreNoise > 0.7 && oreNoise2 > 0.3) block = BLOCK.DIAMOND_ORE;
                        else if (y < 32 && oreNoise > 0.65 && oreNoise2 > 0.2) block = BLOCK.GOLD_ORE;
                        else if (y < 48 && oreNoise > 0.6) block = BLOCK.IRON_ORE;
                        else if (y < 64 && oreNoise2 > 0.55) block = BLOCK.COAL_ORE;
                    } else if (y < height) {
                        if (temp > 0.3 && height <= SEA_LEVEL + 2) {
                            block = y < height - 2 ? BLOCK.SANDSTONE : BLOCK.SAND;
                        } else {
                            block = BLOCK.DIRT;
                        }
                    } else if (y === height) {
                        if (height <= SEA_LEVEL) {
                            block = temp > 0.3 ? BLOCK.SAND : BLOCK.DIRT;
                        } else if (temp < -0.5) {
                            block = BLOCK.SNOW_GRASS;
                        } else if (temp > 0.3 && height <= SEA_LEVEL + 3) {
                            block = BLOCK.SAND;
                        } else if (height <= SEA_LEVEL + 2) {
                            block = BLOCK.SAND;
                        } else {
                            block = BLOCK.GRASS;
                        }
                    } else if (y <= SEA_LEVEL) {
                        block = BLOCK.WATER;
                    }

                    // Cave generation
                    if (block !== BLOCK.AIR && block !== BLOCK.WATER && block !== BLOCK.BEDROCK && y > 1 && y < height - 5) {
                        const cave1 = n3.noise3D(wx * 0.03, y * 0.04, wz * 0.03);
                        const cave2 = n.noise3D(wx * 0.05, y * 0.06, wz * 0.05);
                        if (cave1 > 0.55 && cave2 > 0.45) block = BLOCK.AIR;
                        const bigCave = n3.noise3D(wx * 0.015, y * 0.02, wz * 0.015);
                        if (bigCave > 0.65) block = BLOCK.AIR;
                    }

                    if (block !== BLOCK.AIR) {
                        chunk.setBlock(lx, y, lz, block);
                    }
                }
            }
        }

        this.generateTrees(chunk);

        chunk.generated = true;
        chunk.dirty = true;
        return chunk;
    }

    generateTrees(chunk) {
        const cx = chunk.cx, cz = chunk.cz;

        for (let lx = -3; lx < CHUNK_SIZE + 3; lx++) {
            for (let lz = -3; lz < CHUNK_SIZE + 3; lz++) {
                const wx = cx * CHUNK_SIZE + lx;
                const wz = cz * CHUNK_SIZE + lz;

                const hash = this.treeHash(wx, wz);
                const temp = this.getTemperature(wx, wz);
                if (hash > 0.985 || temp < -0.5 || temp > 0.4) continue;

                const height = this.getHeight(wx, wz);
                if (height <= SEA_LEVEL + 1) continue;

                // Only check from already-generated chunks so we don't read ungenerated terrain
                const treeChunk = this.getChunk(Math.floor(wx / CHUNK_SIZE), Math.floor(wz / CHUNK_SIZE));
                if (!treeChunk || !treeChunk.generated) continue;

                const blockAtSurface = this.getBlock(wx, height, wz);
                if (blockAtSurface !== BLOCK.GRASS) continue;

                const treeHeight = 4 + ((hash * 3) | 0);
                this.placeTree(chunk, lx, height + 1, lz, treeHeight, hash);
            }
        }
    }

    treeHash(wx, wz) {
        let h = (wx * 374761393 + wz * 668265263) & 0xffffffff;
        h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff;
        h = (h ^ (h >> 16)) & 0xffffffff;
        return (h & 0x7fffffff) / 2147483647;
    }

    placeTree(chunk, lx, baseY, lz, height, hashSeed) {
        let treeRng = (hashSeed * 2147483647) | 0;
        const treeRand = () => { treeRng = (treeRng * 16807) % 2147483647; return (treeRng & 0x7fffffff) / 2147483647; };

        for (let y = 0; y < height; y++) {
            const wy = baseY + y;
            if (lx >= 0 && lx < CHUNK_SIZE && lz >= 0 && lz < CHUNK_SIZE && wy < CHUNK_HEIGHT) {
                if (chunk.getBlock(lx, wy, lz) === BLOCK.AIR) {
                    chunk.setBlock(lx, wy, lz, BLOCK.OAK_LOG);
                }
            }
        }

        const leafStart = baseY + height - 3;
        const leafEnd = baseY + height + 1;
        for (let dy = leafStart; dy <= leafEnd; dy++) {
            const radius = dy < leafEnd ? 2 : 1;
            for (let dx = -radius; dx <= radius; dx++) {
                for (let dz = -radius; dz <= radius; dz++) {
                    if (dx === 0 && dz === 0 && dy < leafEnd) continue;
                    if (Math.abs(dx) === radius && Math.abs(dz) === radius && treeRand() < 0.3) continue;
                    const tx = lx + dx, tz = lz + dz;
                    if (tx >= 0 && tx < CHUNK_SIZE && tz >= 0 && tz < CHUNK_SIZE && dy >= 0 && dy < CHUNK_HEIGHT) {
                        if (chunk.getBlock(tx, dy, tz) === BLOCK.AIR) {
                            chunk.setBlock(tx, dy, tz, BLOCK.OAK_LEAVES);
                        }
                    }
                }
            }
        }
    }

    ensureChunk(cx, cz) {
        const key = this.chunkKey(cx, cz);
        if (!this.chunks.has(key)) {
            this.chunks.set(key, new Chunk(cx, cz));
        }
        return this.chunks.get(key);
    }

    loadChunk(cx, cz) {
        let chunk = this.getChunk(cx, cz);
        if (!chunk) chunk = this.ensureChunk(cx, cz);
        if (!chunk.generated) this.generateChunk(cx, cz);
        return chunk;
    }

    unloadChunk(cx, cz) {
        const key = this.chunkKey(cx, cz);
        const chunk = this.chunks.get(key);
        if (chunk) {
            if (chunk.solidMesh) {
                chunk.solidMesh.geometry.dispose();
                if (scene) scene.remove(chunk.solidMesh);
            }
            if (chunk.waterMesh) {
                chunk.waterMesh.geometry.dispose();
                if (scene) scene.remove(chunk.waterMesh);
            }
            this.chunks.delete(key);
        }
    }
}

// ============================================================
// CHUNK MESH BUILDER
// ============================================================

const FACE_DIRS = [
    { name: 'top',    dir: [0,1,0],   norms: [0,1,0],  verts: [[0,1,0],[0,1,1],[1,1,1],[1,1,0]], uvDir: 'top', faceShade: 1.0 },
    { name: 'bottom', dir: [0,-1,0],  norms: [0,-1,0], verts: [[0,0,0],[1,0,0],[1,0,1],[0,0,1]], uvDir: 'bottom', faceShade: 0.5 },
    { name: 'north',  dir: [0,0,-1],  norms: [0,0,-1], verts: [[1,0,0],[0,0,0],[0,1,0],[1,1,0]], uvDir: 'side', faceShade: 0.7 },
    { name: 'south',  dir: [0,0,1],   norms: [0,0,1],  verts: [[0,0,1],[1,0,1],[1,1,1],[0,1,1]], uvDir: 'side', faceShade: 0.7 },
    { name: 'east',   dir: [1,0,0],   norms: [1,0,0],  verts: [[1,0,1],[1,0,0],[1,1,0],[1,1,1]], uvDir: 'side', faceShade: 0.85 },
    { name: 'west',   dir: [-1,0,0],  norms: [-1,0,0], verts: [[0,0,0],[0,0,1],[0,1,1],[0,1,0]], uvDir: 'side', faceShade: 0.85 },
];

function computeAO(side1, side2, corner) {
    if (side1 && side2) return 0;
    return 3 - (side1 + side2 + corner);
}

function buildChunkMesh(world, chunk, atlasRows) {
    const positions = [];
    const uvs = [];
    const colors = [];
    const normals = [];
    const waterPositions = [];
    const waterUvs = [];
    const waterColors = [];
    const waterNormals = [];

    const cx = chunk.cx * CHUNK_SIZE;
    const cz = chunk.cz * CHUNK_SIZE;

    for (let ly = 0; ly < CHUNK_HEIGHT; ly++) {
        for (let lz = 0; lz < CHUNK_SIZE; lz++) {
            for (let lx = 0; lx < CHUNK_SIZE; lx++) {
                const block = chunk.getBlock(lx, ly, lz);
                if (block === BLOCK.AIR) continue;

                const wx = cx + lx;
                const wz = cz + lz;
                const texInfo = BLOCK_TEXTURES[block];
                if (!texInfo) continue;

                const isWaterBlock = isWater(block);
                const targetArr = isWaterBlock ? waterPositions : positions;
                const uvArr = isWaterBlock ? waterUvs : uvs;
                const colorArr = isWaterBlock ? waterColors : colors;
                const normArr = isWaterBlock ? waterNormals : normals;

                for (const face of FACE_DIRS) {
                    const nx = lx + face.dir[0];
                    const ny = ly + face.dir[1];
                    const nz = lz + face.dir[2];

                    let neighbor;
                    if (nx >= 0 && nx < CHUNK_SIZE && ny >= 0 && ny < CHUNK_HEIGHT && nz >= 0 && nz < CHUNK_SIZE) {
                        neighbor = chunk.getBlock(nx, ny, nz);
                    } else {
                        neighbor = world.getBlock(wx + face.dir[0], ly + face.dir[1], wz + face.dir[2]);
                    }

                    if (isWaterBlock) {
                        if (isWater(neighbor)) continue;
                        if (isSolid(neighbor) && !isTransparent(neighbor)) continue;
                    } else {
                        if (!isTransparent(neighbor)) continue;
                    }

                    let texIdx;
                    if (face.uvDir === 'top') texIdx = texInfo[0];
                    else if (face.uvDir === 'side') texIdx = texInfo[1];
                    else texIdx = texInfo[2];

                    const texCol = texIdx % ATLAS_COLS;
                    const texRow = Math.floor(texIdx / ATLAS_COLS);
                    const uBase = texCol / ATLAS_COLS;
                    const vBase = 1.0 - (texRow + 1) / atlasRows;
                    const uSize = 1.0 / ATLAS_COLS;
                    const vSize = 1.0 / atlasRows;

                    const aoValues = [];
                    if (!isWaterBlock) {
                        for (const vert of face.verts) {
                            const vdx = vert[0] === 0 ? -1 : 1;
                            const vdz = vert[2] === 0 ? -1 : 1;
                            let s1, s2, c;
                            if (face.dir[1] !== 0) {
                                s1 = isSolid(world.getBlock(wx + vdx, ly + face.dir[1], wz));
                                s2 = isSolid(world.getBlock(wx, ly + face.dir[1], wz + vdz));
                                c = isSolid(world.getBlock(wx + vdx, ly + face.dir[1], wz + vdz));
                            } else if (face.dir[0] !== 0) {
                                const vdy = vert[1] === 0 ? -1 : 1;
                                s1 = isSolid(world.getBlock(wx + face.dir[0], ly + vdy, wz));
                                s2 = isSolid(world.getBlock(wx + face.dir[0], ly, wz + vdz));
                                c = isSolid(world.getBlock(wx + face.dir[0], ly + vdy, wz + vdz));
                            } else {
                                const vdy = vert[1] === 0 ? -1 : 1;
                                s1 = isSolid(world.getBlock(wx + vdx, ly + vdy, wz));
                                s2 = isSolid(world.getBlock(wx, ly + vdy, wz + face.dir[2]));
                                c = isSolid(world.getBlock(wx + vdx, ly + vdy, wz + face.dir[2]));
                            }
                            aoValues.push(computeAO(s1, s2, c));
                        }
                    } else {
                        aoValues.push(3, 3, 3, 3);
                    }

                    const flip = aoValues[0] + aoValues[2] < aoValues[1] + aoValues[3];
                    const faceUVs = [[0,0],[1,0],[1,1],[0,1]];
                    const indices = flip ? [0,1,3,3,1,2] : [0,1,2,0,2,3];

                    for (const idx of indices) {
                        const v = face.verts[idx];
                        targetArr.push(wx + v[0], ly + v[1], wz + v[2]);
                        normArr.push(face.norms[0], face.norms[1], face.norms[2]);

                        const uv = faceUVs[idx];
                        uvArr.push(uBase + uv[0] * uSize, vBase + uv[1] * vSize);

                        const ao = aoValues[idx];
                        const aoFactor = [0.4, 0.6, 0.8, 1.0][ao];
                        const brightness = face.faceShade * aoFactor;
                        colorArr.push(brightness, brightness, brightness);
                    }
                }
            }
        }
    }

    const result = { solid: null, water: null };

    if (positions.length > 0) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
        geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
        geom.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
        geom.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
        result.solid = geom;
    }

    if (waterPositions.length > 0) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.Float32BufferAttribute(waterPositions, 3));
        geom.setAttribute('uv', new THREE.Float32BufferAttribute(waterUvs, 2));
        geom.setAttribute('color', new THREE.Float32BufferAttribute(waterColors, 3));
        geom.setAttribute('normal', new THREE.Float32BufferAttribute(waterNormals, 3));
        result.water = geom;
    }

    return result;
}

// ============================================================
// VOXEL RAYCASTER (DDA)
// ============================================================

function voxelRaycast(world, origin, direction, maxDist) {
    let x = Math.floor(origin.x);
    let y = Math.floor(origin.y);
    let z = Math.floor(origin.z);

    const stepX = direction.x >= 0 ? 1 : -1;
    const stepY = direction.y >= 0 ? 1 : -1;
    const stepZ = direction.z >= 0 ? 1 : -1;

    const tDeltaX = direction.x !== 0 ? Math.abs(1 / direction.x) : Infinity;
    const tDeltaY = direction.y !== 0 ? Math.abs(1 / direction.y) : Infinity;
    const tDeltaZ = direction.z !== 0 ? Math.abs(1 / direction.z) : Infinity;

    let tMaxX = direction.x !== 0
        ? ((stepX > 0 ? x + 1 - origin.x : origin.x - x) / Math.abs(direction.x))
        : Infinity;
    let tMaxY = direction.y !== 0
        ? ((stepY > 0 ? y + 1 - origin.y : origin.y - y) / Math.abs(direction.y))
        : Infinity;
    let tMaxZ = direction.z !== 0
        ? ((stepZ > 0 ? z + 1 - origin.z : origin.z - z) / Math.abs(direction.z))
        : Infinity;

    let face = [0, 0, 0];
    let dist = 0;

    for (let i = 0; i < maxDist * 3; i++) {
        const block = world.getBlock(x, y, z);
        if (block !== BLOCK.AIR && block !== BLOCK.WATER) {
            return { x, y, z, block, face };
        }

        if (tMaxX < tMaxY) {
            if (tMaxX < tMaxZ) {
                dist = tMaxX; x += stepX; tMaxX += tDeltaX; face = [-stepX, 0, 0];
            } else {
                dist = tMaxZ; z += stepZ; tMaxZ += tDeltaZ; face = [0, 0, -stepZ];
            }
        } else {
            if (tMaxY < tMaxZ) {
                dist = tMaxY; y += stepY; tMaxY += tDeltaY; face = [0, -stepY, 0];
            } else {
                dist = tMaxZ; z += stepZ; tMaxZ += tDeltaZ; face = [0, 0, -stepZ];
            }
        }

        if (dist > maxDist) break;
    }

    return null;
}

// ============================================================
// PLAYER & PHYSICS
// ============================================================

class Player {
    constructor() {
        this.position = new THREE.Vector3(0, 80, 0);
        this.velocity = new THREE.Vector3(0, 0, 0);
        this.yaw = Math.PI;
        this.pitch = 0;
        this.width = 0.6;
        this.height = 1.8;
        this.eyeHeight = 1.62;
        this.onGround = false;
        this.flying = false;
        this.sprinting = false;

        this.hotbar = [
            BLOCK.GRASS, BLOCK.DIRT, BLOCK.STONE, BLOCK.OAK_LOG,
            BLOCK.OAK_PLANKS, BLOCK.COBBLESTONE, BLOCK.BRICK, BLOCK.GLASS, BLOCK.SAND
        ];
        this.selectedSlot = 0;
        this.selectedBlock = this.hotbar[0];

        this.walkSpeed = 4.3;
        this.sprintSpeed = 5.6;
        this.flySpeed = 10;
        this.jumpVelocity = 7.5;
        this.gravity = -25;
        this.terminalVelocity = -50;

        this.keys = {};
        this.mouseDX = 0;
        this.mouseDY = 0;
        this.mouseSensitivity = 0.002;
    }

    getEyePosition() {
        return new THREE.Vector3(
            this.position.x,
            this.position.y + this.eyeHeight,
            this.position.z
        );
    }

    getLookDirection() {
        const dir = new THREE.Vector3(0, 0, -1);
        const euler = new THREE.Euler(this.pitch, this.yaw, 0, 'YXZ');
        dir.applyEuler(euler);
        return dir.normalize();
    }

    update(dt, world) {
        this.yaw -= this.mouseDX * this.mouseSensitivity;
        this.pitch -= this.mouseDY * this.mouseSensitivity;
        this.pitch = Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, this.pitch));
        this.mouseDX = 0;
        this.mouseDY = 0;

        const forward = new THREE.Vector3(-Math.sin(this.yaw), 0, -Math.cos(this.yaw));
        const right = new THREE.Vector3(Math.cos(this.yaw), 0, -Math.sin(this.yaw));

        const inputDir = new THREE.Vector3(0, 0, 0);
        let speed = this.walkSpeed;
        this.sprinting = false;

        if (this.keys['KeyW'] || this.keys['ArrowUp']) inputDir.add(forward);
        if (this.keys['KeyS'] || this.keys['ArrowDown']) inputDir.sub(forward);
        if (this.keys['KeyD'] || this.keys['ArrowRight']) inputDir.add(right);
        if (this.keys['KeyA'] || this.keys['ArrowLeft']) inputDir.sub(right);

        if (inputDir.lengthSq() > 0) {
            inputDir.normalize();
            if (this.keys['ShiftLeft'] || this.keys['ShiftRight']) {
                this.sprinting = true;
                speed = this.sprintSpeed;
            }
        }

        if (this.flying) {
            speed = this.flySpeed;
            if (this.keys['ShiftLeft'] || this.keys['ShiftRight']) speed = this.flySpeed * 2;
            this.velocity.x = inputDir.x * speed;
            this.velocity.z = inputDir.z * speed;
            this.velocity.y = 0;
            if (this.keys['Space']) this.velocity.y = speed;
            if (this.keys['ControlLeft'] || this.keys['ControlRight']) this.velocity.y = -speed;
        } else {
            this.velocity.x = inputDir.x * speed;
            this.velocity.z = inputDir.z * speed;
            this.velocity.y += this.gravity * dt;
            if (this.velocity.y < this.terminalVelocity) this.velocity.y = this.terminalVelocity;
            if (this.keys['Space'] && this.onGround) {
                this.velocity.y = this.jumpVelocity;
                this.onGround = false;
            }
        }

        this.moveWithCollision(dt, world);
    }

    moveWithCollision(dt, world) {
        // X
        this.position.x += this.velocity.x * dt;
        if (this.checkCollision(world)) {
            this.position.x -= this.velocity.x * dt;
            this.velocity.x = 0;
        }
        // Y
        const prevY = this.position.y;
        this.position.y += this.velocity.y * dt;
        if (this.checkCollision(world)) {
            this.position.y = prevY;
            if (this.velocity.y < 0) this.onGround = true;
            this.velocity.y = 0;
        } else {
            if (!this.flying) this.onGround = false;
        }
        // Z
        const prevZ = this.position.z;
        this.position.z += this.velocity.z * dt;
        if (this.checkCollision(world)) {
            this.position.z = prevZ;
            this.velocity.z = 0;
        }

        if (this.position.y < 0) {
            this.position.y = 80;
            this.velocity.y = 0;
        }
    }

    checkCollision(world) {
        const hw = this.width / 2;
        const minX = Math.floor(this.position.x - hw);
        const maxX = Math.floor(this.position.x + hw);
        const minY = Math.floor(this.position.y);
        const maxY = Math.floor(this.position.y + this.height);
        const minZ = Math.floor(this.position.z - hw);
        const maxZ = Math.floor(this.position.z + hw);

        for (let x = minX; x <= maxX; x++) {
            for (let y = minY; y <= maxY; y++) {
                for (let z = minZ; z <= maxZ; z++) {
                    if (isSolid(world.getBlock(x, y, z))) {
                        if (this.position.x + hw > x && this.position.x - hw < x + 1 &&
                            this.position.y + this.height > y && this.position.y < y + 1 &&
                            this.position.z + hw > z && this.position.z - hw < z + 1) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }
}

// ============================================================
// GLOBALS
// ============================================================

let scene, camera, renderer;
let world, player;
let solidMaterial, waterMaterial;
let highlightMesh;
let atlasTexture, atlasRows;
let isPointerLocked = false;
let showDebug = false;
let gameInitialized = false;

// ============================================================
// INIT
// ============================================================

function init() {
    try {
        // Scene
        scene = new THREE.Scene();
        scene.background = new THREE.Color(0x87CEEB);
        scene.fog = new THREE.Fog(0x87CEEB, FOG_NEAR, FOG_FAR);

        // Camera
        camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, FOG_FAR + 100);

        // Renderer
        renderer = new THREE.WebGLRenderer({ antialias: false });
        renderer.setSize(window.innerWidth, window.innerHeight);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        renderer.domElement.id = 'game-canvas';
        document.body.appendChild(renderer.domElement);

        // Lighting
        const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
        ambientLight.name = 'ambient';
        scene.add(ambientLight);
        const sunLight = new THREE.DirectionalLight(0xffffff, 0.8);
        sunLight.name = 'sun';
        sunLight.position.set(100, 200, 50);
        scene.add(sunLight);

        // Texture atlas
        const atlas = createTextureAtlas();
        atlasRows = atlas.rows;
        atlasTexture = new THREE.CanvasTexture(atlas.canvas);
        atlasTexture.magFilter = THREE.NearestFilter;
        atlasTexture.minFilter = THREE.NearestFilter;
        atlasTexture.wrapS = THREE.RepeatWrapping;
        atlasTexture.wrapT = THREE.RepeatWrapping;

        // Materials
        solidMaterial = new THREE.MeshLambertMaterial({
            map: atlasTexture,
            vertexColors: true,
            side: THREE.FrontSide,
        });

        waterMaterial = new THREE.MeshLambertMaterial({
            map: atlasTexture,
            vertexColors: true,
            transparent: true,
            opacity: 0.65,
            side: THREE.DoubleSide,
        });

        // Block highlight wireframe
        const highlightGeom = new THREE.BoxGeometry(1.005, 1.005, 1.005);
        const highlightEdges = new THREE.EdgesGeometry(highlightGeom);
        highlightMesh = new THREE.LineSegments(highlightEdges, new THREE.LineBasicMaterial({ color: 0x000000, linewidth: 2 }));
        highlightMesh.visible = false;
        scene.add(highlightMesh);

        // World
        world = new World(WORLD_SEED);

        // Find spawn height
        const spawnHeight = world.getHeight(0, 0) + 3;

        // Player
        player = new Player();
        player.position.set(0.5, spawnHeight, 0.5);

        // Generate only the immediate chunks around spawn first (small radius)
        const immediateRadius = 3;
        for (let dx = -immediateRadius; dx <= immediateRadius; dx++) {
            for (let dz = -immediateRadius; dz <= immediateRadius; dz++) {
                world.loadChunk(dx, dz);
            }
        }
        // Build meshes for those chunks immediately
        rebuildDirtyChunks(999);

        // UI
        createHotbar();

        // Events
        setupEvents();

        gameInitialized = true;
        console.log(`Game initialized. Seed: ${WORLD_SEED}, Spawn Y: ${spawnHeight}`);

        // Start loop
        requestAnimationFrame(animate);

    } catch (err) {
        console.error('Game init failed:', err);
        document.getElementById('overlay').innerHTML = `
            <h1 style="color:#f55;font-size:32px;">Error</h1>
            <div style="color:#f88;font-size:14px;max-width:500px;text-align:center;margin-top:20px;">
                ${err.message}<br><br>
                <span style="color:#aaa;">Check the browser console (F12) for details.</span>
            </div>
        `;
    }
}

// ============================================================
// EVENTS
// ============================================================

function setupEvents() {
    // Overlay click -> pointer lock
    document.getElementById('overlay').addEventListener('click', () => {
        if (renderer && renderer.domElement) {
            renderer.domElement.requestPointerLock();
        }
    });

    document.addEventListener('pointerlockchange', () => {
        isPointerLocked = document.pointerLockElement === renderer.domElement;
        document.getElementById('overlay').style.display = isPointerLocked ? 'none' : 'flex';
    });

    // Keyboard
    document.addEventListener('keydown', (e) => {
        if (!player) return;
        player.keys[e.code] = true;

        if (e.code === 'KeyF') {
            player.flying = !player.flying;
            player.velocity.y = 0;
        }

        if (e.code === 'F3') {
            e.preventDefault();
            showDebug = !showDebug;
            document.getElementById('debug').style.display = showDebug ? 'block' : 'none';
        }

        if (e.code >= 'Digit1' && e.code <= 'Digit9') {
            player.selectedSlot = parseInt(e.code.charAt(5)) - 1;
            player.selectedBlock = player.hotbar[player.selectedSlot];
            updateHotbar();
        }
    });

    document.addEventListener('keyup', (e) => {
        if (!player) return;
        player.keys[e.code] = false;
    });

    // Mouse
    document.addEventListener('mousemove', (e) => {
        if (isPointerLocked && player) {
            player.mouseDX += e.movementX;
            player.mouseDY += e.movementY;
        }
    });

    document.addEventListener('mousedown', (e) => {
        if (!isPointerLocked || !player) return;
        if (e.button === 0) breakBlock();
        else if (e.button === 2) placeBlock();
    });

    document.addEventListener('contextmenu', (e) => e.preventDefault());

    document.addEventListener('wheel', (e) => {
        if (!isPointerLocked || !player) return;
        if (e.deltaY > 0) {
            player.selectedSlot = (player.selectedSlot + 1) % player.hotbar.length;
        } else {
            player.selectedSlot = (player.selectedSlot - 1 + player.hotbar.length) % player.hotbar.length;
        }
        player.selectedBlock = player.hotbar[player.selectedSlot];
        updateHotbar();
    });

    window.addEventListener('resize', () => {
        if (!camera || !renderer) return;
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });
}

// ============================================================
// BLOCK INTERACTION
// ============================================================

function breakBlock() {
    const eyePos = player.getEyePosition();
    const lookDir = player.getLookDirection();
    const hit = voxelRaycast(world, eyePos, lookDir, 6);
    if (hit && hit.block !== BLOCK.BEDROCK) {
        world.setBlock(hit.x, hit.y, hit.z, BLOCK.AIR);
        rebuildAffectedChunks(hit.x, hit.y, hit.z);
    }
}

function placeBlock() {
    const eyePos = player.getEyePosition();
    const lookDir = player.getLookDirection();
    const hit = voxelRaycast(world, eyePos, lookDir, 6);
    if (hit) {
        const px = hit.x + hit.face[0];
        const py = hit.y + hit.face[1];
        const pz = hit.z + hit.face[2];

        const hw = player.width / 2;
        if (px + 1 > player.position.x - hw && px < player.position.x + hw &&
            py + 1 > player.position.y && py < player.position.y + player.height &&
            pz + 1 > player.position.z - hw && pz < player.position.z + hw) {
            return;
        }

        world.setBlock(px, py, pz, player.selectedBlock);
        rebuildAffectedChunks(px, py, pz);
    }
}

function rebuildAffectedChunks(bx, by, bz) {
    const cx = Math.floor(bx / CHUNK_SIZE);
    const cz = Math.floor(bz / CHUNK_SIZE);
    const chunk = world.getChunk(cx, cz);
    if (chunk) chunk.dirty = true;

    const lx = ((bx % CHUNK_SIZE) + CHUNK_SIZE) % CHUNK_SIZE;
    const lz = ((bz % CHUNK_SIZE) + CHUNK_SIZE) % CHUNK_SIZE;

    if (lx === 0) { const c = world.getChunk(cx-1, cz); if (c) c.dirty = true; }
    if (lx === CHUNK_SIZE-1) { const c = world.getChunk(cx+1, cz); if (c) c.dirty = true; }
    if (lz === 0) { const c = world.getChunk(cx, cz-1); if (c) c.dirty = true; }
    if (lz === CHUNK_SIZE-1) { const c = world.getChunk(cx, cz+1); if (c) c.dirty = true; }
}

// ============================================================
// CHUNK MANAGEMENT
// ============================================================

function updateChunks() {
    const pcx = Math.floor(player.position.x / CHUNK_SIZE);
    const pcz = Math.floor(player.position.z / CHUNK_SIZE);

    const neededChunks = new Set();
    for (let dx = -RENDER_DISTANCE; dx <= RENDER_DISTANCE; dx++) {
        for (let dz = -RENDER_DISTANCE; dz <= RENDER_DISTANCE; dz++) {
            const cx = pcx + dx;
            const cz = pcz + dz;
            const dist = Math.sqrt(dx*dx + dz*dz);
            if (dist > RENDER_DISTANCE + 0.5) continue;
            neededChunks.add(world.chunkKey(cx, cz));
            // Only generate a few new chunks per frame to avoid freezing
            if (!world.getChunk(cx, cz) || !world.getChunk(cx, cz).generated) {
                world.loadChunk(cx, cz);
            }
        }
    }

    // Unload far chunks
    for (const [key, chunk] of world.chunks) {
        if (!neededChunks.has(key)) {
            world.unloadChunk(chunk.cx, chunk.cz);
        }
    }
}

function rebuildDirtyChunks(limit) {
    // Sort by distance for priority
    const pcx = Math.floor(player.position.x / CHUNK_SIZE);
    const pcz = Math.floor(player.position.z / CHUNK_SIZE);

    const dirtyChunks = [];
    for (const [key, chunk] of world.chunks) {
        if (!chunk.dirty || !chunk.generated) continue;
        const dx = chunk.cx - pcx;
        const dz = chunk.cz - pcz;
        dirtyChunks.push({ chunk, dist: dx*dx + dz*dz });
    }
    dirtyChunks.sort((a, b) => a.dist - b.dist);

    let rebuilt = 0;
    for (const { chunk } of dirtyChunks) {
        if (rebuilt >= limit) break;

        const dx = chunk.cx - pcx;
        const dz = chunk.cz - pcz;
        const dist = Math.sqrt(dx*dx + dz*dz);
        if (dist > RENDER_DISTANCE + 1) continue;

        if (chunk.solidMesh) {
            chunk.solidMesh.geometry.dispose();
            scene.remove(chunk.solidMesh);
            chunk.solidMesh = null;
        }
        if (chunk.waterMesh) {
            chunk.waterMesh.geometry.dispose();
            scene.remove(chunk.waterMesh);
            chunk.waterMesh = null;
        }

        const meshData = buildChunkMesh(world, chunk, atlasRows);

        if (meshData.solid) {
            chunk.solidMesh = new THREE.Mesh(meshData.solid, solidMaterial);
            chunk.solidMesh.frustumCulled = true;
            scene.add(chunk.solidMesh);
        }

        if (meshData.water) {
            chunk.waterMesh = new THREE.Mesh(meshData.water, waterMaterial);
            chunk.waterMesh.frustumCulled = true;
            scene.add(chunk.waterMesh);
        }

        chunk.dirty = false;
        rebuilt++;
    }
}

// ============================================================
// HIGHLIGHT & UI
// ============================================================

function updateHighlight() {
    const eyePos = player.getEyePosition();
    const lookDir = player.getLookDirection();
    const hit = voxelRaycast(world, eyePos, lookDir, 6);

    if (hit) {
        highlightMesh.position.set(hit.x + 0.5, hit.y + 0.5, hit.z + 0.5);
        highlightMesh.visible = true;
    } else {
        highlightMesh.visible = false;
    }
}

function updateDebug() {
    if (!showDebug) return;
    const pos = player.position;
    const cx = Math.floor(pos.x / CHUNK_SIZE);
    const cz = Math.floor(pos.z / CHUNK_SIZE);
    const facing = (() => {
        const y = ((player.yaw * 180 / Math.PI) % 360 + 360) % 360;
        if (y >= 45 && y < 135) return 'West';
        if (y >= 135 && y < 225) return 'North';
        if (y >= 225 && y < 315) return 'East';
        return 'South';
    })();

    document.getElementById('debug').innerHTML = `
        <b>Minecraft Clone Debug</b><br>
        FPS: ${fps}<br>
        XYZ: ${pos.x.toFixed(1)} / ${pos.y.toFixed(1)} / ${pos.z.toFixed(1)}<br>
        Chunk: ${cx}, ${cz}<br>
        Facing: ${facing}<br>
        ${player.flying ? 'Flying' : player.onGround ? 'On Ground' : 'Falling'}<br>
        Chunks: ${world.chunks.size}<br>
        Seed: ${WORLD_SEED}
    `;
}

function updateBlockInfo() {
    const eyePos = player.getEyePosition();
    const lookDir = player.getLookDirection();
    const hit = voxelRaycast(world, eyePos, lookDir, 6);
    const el = document.getElementById('block-info');
    el.textContent = hit ? (BLOCK_NAMES[hit.block] || `Block ${hit.block}`) : '';
}

function createHotbar() {
    const hotbarEl = document.getElementById('hotbar');
    hotbarEl.innerHTML = '';

    for (let i = 0; i < player.hotbar.length; i++) {
        const slot = document.createElement('div');
        slot.className = 'hotbar-slot' + (i === player.selectedSlot ? ' selected' : '');

        const num = document.createElement('span');
        num.className = 'slot-num';
        num.textContent = i + 1;
        slot.appendChild(num);

        const blockType = player.hotbar[i];
        const texInfo = BLOCK_TEXTURES[blockType];
        if (texInfo && atlasTexture && atlasTexture.image) {
            const miniCanvas = document.createElement('canvas');
            miniCanvas.width = TEX_SIZE;
            miniCanvas.height = TEX_SIZE;
            slot.appendChild(miniCanvas);
            drawBlockIcon(miniCanvas, blockType);
        }

        hotbarEl.appendChild(slot);
    }
}

function drawBlockIcon(canvas, blockType) {
    const ctx = canvas.getContext('2d');
    const texInfo = BLOCK_TEXTURES[blockType];
    if (!texInfo || !atlasTexture || !atlasTexture.image) return;

    const atlasCanvas = atlasTexture.image;
    const srcSize = TEX_SIZE;
    const iconSize = 14;
    const offset = 1;

    const topIdx = texInfo[0];
    const topCol = topIdx % ATLAS_COLS;
    const topRow = Math.floor(topIdx / ATLAS_COLS);
    ctx.drawImage(atlasCanvas, topCol * srcSize, topRow * srcSize, srcSize, srcSize, offset, 0, iconSize, iconSize);

    const sideIdx = texInfo[1];
    const sideCol = sideIdx % ATLAS_COLS;
    const sideRow = Math.floor(sideIdx / ATLAS_COLS);
    ctx.drawImage(atlasCanvas, sideCol * srcSize, sideRow * srcSize, srcSize, srcSize, offset, 0, iconSize, iconSize);
}

function updateHotbar() {
    const slots = document.querySelectorAll('.hotbar-slot');
    slots.forEach((slot, i) => {
        slot.className = 'hotbar-slot' + (i === player.selectedSlot ? ' selected' : '');
    });
}

// ============================================================
// DAY/NIGHT CYCLE
// ============================================================

let dayTime = 6000; // Start at noon
const DAY_LENGTH = 600;

function updateDayNight(dt) {
    dayTime = (dayTime + (dt / DAY_LENGTH) * 24000) % 24000;

    let skyColor, fogColor, sunIntensity, ambientIntensity;

    if (dayTime < 2000) {
        const t = dayTime / 2000;
        skyColor = lerpColor(0x1a1a2e, 0x87CEEB, t);
        fogColor = skyColor;
        sunIntensity = t * 0.8;
        ambientIntensity = 0.2 + t * 0.4;
    } else if (dayTime < 10000) {
        skyColor = 0x87CEEB;
        fogColor = 0x87CEEB;
        sunIntensity = 0.8;
        ambientIntensity = 0.6;
    } else if (dayTime < 12000) {
        const t = (dayTime - 10000) / 2000;
        skyColor = lerpColor(0x87CEEB, 0x0a0a1a, t);
        fogColor = skyColor;
        sunIntensity = 0.8 * (1 - t);
        ambientIntensity = 0.6 - t * 0.45;
    } else if (dayTime < 22000) {
        skyColor = 0x0a0a1a;
        fogColor = 0x0a0a1a;
        sunIntensity = 0.05;
        ambientIntensity = 0.15;
    } else {
        const t = (dayTime - 22000) / 2000;
        skyColor = lerpColor(0x0a0a1a, 0x1a1a2e, t);
        fogColor = skyColor;
        sunIntensity = 0.05 + t * 0.1;
        ambientIntensity = 0.15 + t * 0.05;
    }

    scene.background.setHex(skyColor);
    scene.fog.color.setHex(fogColor);

    const ambLight = scene.getObjectByName('ambient');
    if (ambLight) ambLight.intensity = ambientIntensity;
    const sunLight = scene.getObjectByName('sun');
    if (sunLight) {
        sunLight.intensity = sunIntensity;
        const angle = (dayTime / 24000) * Math.PI * 2;
        sunLight.position.set(Math.cos(angle) * 100, Math.sin(angle) * 200, 50);
    }
}

function lerpColor(c1, c2, t) {
    const r1 = (c1 >> 16) & 0xff, g1 = (c1 >> 8) & 0xff, b1 = c1 & 0xff;
    const r2 = (c2 >> 16) & 0xff, g2 = (c2 >> 8) & 0xff, b2 = c2 & 0xff;
    const r = Math.round(r1 + (r2 - r1) * t);
    const g = Math.round(g1 + (g2 - g1) * t);
    const b = Math.round(b1 + (b2 - b1) * t);
    return (r << 16) | (g << 8) | b;
}

// ============================================================
// GAME LOOP
// ============================================================

let lastTime = 0;
let frameCount = 0;
let fpsTime = 0;
let fps = 60;
let chunkUpdateTimer = 0;

function animate(currentTime = 0) {
    requestAnimationFrame(animate);

    const dt = Math.min((currentTime - lastTime) / 1000, 0.05);
    lastTime = currentTime;

    frameCount++;
    fpsTime += dt;
    if (fpsTime >= 1) {
        fps = frameCount;
        frameCount = 0;
        fpsTime = 0;
    }

    if (!gameInitialized) return;

    updateDayNight(dt);

    if (isPointerLocked && player) {
        player.update(dt, world);

        camera.rotation.order = 'YXZ';
        camera.rotation.set(player.pitch, player.yaw, 0);
        camera.position.copy(player.getEyePosition());

        // Throttle chunk updates
        chunkUpdateTimer += dt;
        if (chunkUpdateTimer > 0.2) {
            chunkUpdateTimer = 0;
            updateChunks();
        }

        rebuildDirtyChunks(4);
        updateHighlight();
        updateDebug();
        updateBlockInfo();
    } else if (player) {
        // Even when not locked, keep camera at player position
        camera.rotation.order = 'YXZ';
        camera.rotation.set(player.pitch, player.yaw, 0);
        camera.position.copy(player.getEyePosition());
    }

    renderer.render(scene, camera);
}

// ============================================================
// STARTUP
// ============================================================

// Wait for Three.js to be available, then init
function tryInit() {
    if (typeof THREE !== 'undefined') {
        init();
    } else {
        document.getElementById('overlay').innerHTML = `
            <h1 style="color:#f55;font-size:32px;">Loading Error</h1>
            <div style="color:#f88;font-size:14px;max-width:500px;text-align:center;margin-top:20px;">
                Three.js library failed to load from CDN.<br>
                Please check your internet connection and reload.
            </div>
        `;
    }
}

// Defer init to ensure DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', tryInit);
} else {
    tryInit();
}
