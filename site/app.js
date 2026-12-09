const $ = id => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
if (calm) document.querySelectorAll('video').forEach(v => { v.autoplay = false; v.pause(); v.controls = true; });

const file = (b, heat) => `bricks/${String(b.n).padStart(2, '0')}${heat ? 'h' : ''}.webp`;
const show = (el, b, view, heat) => {
  el.style.backgroundImage = `url(${file(b, heat)})`;
  el.style.backgroundPosition = `${view * 100 / 3}% 0`;
};
const div = cls => Object.assign(document.createElement('div'), { className: cls });
// How close the brick's worst view comes to its limit. 1 or more means rejected.
const ratios = b => b.s.map((s, i) => s / LIMITS[i]);
const worst = b => Math.max(...ratios(b));
const robotSaysBad = b => worst(b) >= 1;

/* ---------- game ---------- */
const ROUNDS = 10;
// Brick 68 is left out because the arm was holding two bricks.
const pool = BRICKS.filter(b => b.mark !== null && b.n !== 68);
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
// Why the robot got these bricks wrong (keys of the game text in i18n.js).
const WHY = {
  11: 'thin', 15: 'thin', 24: 'thin', 14: 'finger', 26: 'finger', 44: 'corner', 46: 'corner',
  49: 'camera', 62: 'reflection', 67: 'upsideDown',
};
// phase: 'ask' (waiting for an answer), 'result' (showing the heatmaps) or 'final'.
let deck, at, you, robot, phase, said;

function newGame() {
  const pick = mark => shuffle(pool.filter(b => b.mark === mark)).slice(0, ROUNDS / 2);
  deck = shuffle([...pick(true), ...pick(false)]);
  at = you = robot = 0;
  deal();
}

function deal() {
  const b = deck[at];
  phase = 'ask';
  $('views').replaceChildren(...b.s.map((_, i) => {
    const v = div('view'), shot = div('shot');
    shot.setAttribute('role', 'img');
    show(shot, b, i);
    v.append(shot);
    return v;
  }));
  $('choice').hidden = false;
  $('result').hidden = true;
  if (deck[at + 1]) new Image().src = file(deck[at + 1]);
  new Image().src = file(b, true);
  render();
}

function answer(saidBad) {
  const b = deck[at];
  said = saidBad;
  phase = 'result';
  if (saidBad === b.mark) you++;
  if (robotSaysBad(b) === b.mark) robot++;
  [...$('views').children].forEach((v, i) => {
    const heat = div('shot'), p = document.createElement('p');
    show(heat, b, i, true);
    p.className = b.s[i] >= LIMITS[i] ? 'flag' : 'ok';
    v.append(heat, p);
  });
  $('choice').hidden = true;
  $('result').hidden = false;
  render();
  $('next').focus({ preventScroll: true });
}

function finish() {
  phase = 'final';
  const box = div('final'), big = document.createElement('p'), small = document.createElement('p');
  big.className = 'big';
  box.append(big, small);
  $('views').replaceChildren(box);
  render();
}

// Writes all the game's text, so a language change can redo it at any moment.
function render() {
  $('round').textContent = t('round', { n: Math.min(at + 1, ROUNDS), total: ROUNDS });
  $('score').textContent = t('score', { you, robot });
  if (phase === 'final') {
    const [big, small] = $('views').querySelectorAll('.final p');
    big.textContent = t(you > robot ? 'win' : you === robot ? 'draw' : 'lose');
    small.textContent = t('final', { you, robot, total: ROUNDS }) + (you > robot ? ' ' + t('faster') : '');
    $('verdict').textContent = $('why').textContent = '';
    $('next').textContent = t('playAgain');
    return;
  }
  const b = deck[at];
  [...$('views').children].forEach((v, i) => {
    v.querySelector('.shot').setAttribute('aria-label', t('photo', { n: i + 1 }));
    const p = v.querySelector('p');
    if (p) p.textContent = t(b.s[i] >= LIMITS[i] ? 'flagged' : 'notFlagged', { score: num(b.s[i], 3), limit: num(LIMITS[i], 3) });
  });
  if (phase !== 'result') return;
  const bot = robotSaysBad(b), k = ratios(b).filter(r => r >= 1).length;
  $('verdict').textContent = [
    t(b.mark ? 'hasMark' : 'noMark'),
    t(said === b.mark ? 'youRight' : 'youWrong'),
    t((bot ? 'botBad' : 'botGood') + (bot === b.mark ? 'Right' : 'Wrong'), { k }),
  ].join(' ');
  $('why').textContent = bot !== b.mark ? t('why', { reason: t(WHY[b.n]) }) : '';
  $('next').textContent = t(at + 1 < ROUNDS ? 'next' : 'seeResult');
}

$('say-good').onclick = () => answer(false);
$('say-bad').onclick = () => answer(true);
$('next').onclick = () => { at++; at < ROUNDS ? deal() : at === ROUNDS ? finish() : newGame(); };
document.addEventListener('langchange', render);
newGame();
