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
// Why the robot got these bricks wrong.
const thin = 'We didn’t have enough training photos of thin bricks, so their studs and openings look strange to it.';
const corner = 'The mark is a small black corner on a dark brick, and the heatmap barely reacts to it.';
const finger = 'The mark is partly behind the gripper’s finger. The heatmap sees it, but the score stays just under the limit.';
const WHY = {
  11: thin, 15: thin, 24: thin, 14: finger, 26: finger, 44: corner, 46: corner,
  49: 'In the first photo it also looked at a piece of the wrist camera behind the brick.',
  62: 'The light reflects on the brick, and it took the reflection for a mark.',
  67: 'The brick is upside down, and we didn’t have enough training photos of that.',
};
let deck, at, you, robot;

function newGame() {
  const pick = mark => shuffle(pool.filter(b => b.mark === mark)).slice(0, ROUNDS / 2);
  deck = shuffle([...pick(true), ...pick(false)]);
  at = you = robot = 0;
  deal();
}

function showScore() {
  $('round').textContent = `Brick ${Math.min(at + 1, ROUNDS)} of ${ROUNDS}`;
  $('score').textContent = `You ${you} · Robot ${robot}`;
}

function deal() {
  showScore();
  const b = deck[at];
  $('views').replaceChildren(...b.s.map((_, i) => {
    const v = div('view'), shot = div('shot');
    shot.setAttribute('role', 'img');
    shot.setAttribute('aria-label', `Photo ${i + 1} of the brick`);
    show(shot, b, i);
    v.append(shot);
    return v;
  }));
  $('choice').hidden = false;
  $('result').hidden = true;
  if (deck[at + 1]) new Image().src = file(deck[at + 1]);
  new Image().src = file(b, true);
}

function answer(saidBad) {
  const b = deck[at], bot = robotSaysBad(b), flagged = ratios(b).filter(r => r >= 1).length;
  if (saidBad === b.mark) you++;
  if (bot === b.mark) robot++;
  [...$('views').children].forEach((v, i) => {
    const heat = div('shot'), p = document.createElement('p'), bad = b.s[i] >= LIMITS[i];
    show(heat, b, i, true);
    p.className = bad ? 'flag' : 'ok';
    p.textContent = `${bad ? 'Flagged' : 'Not flagged'}: ${b.s[i].toFixed(3)} (limit ${LIMITS[i].toFixed(3)})`;
    v.append(heat, p);
  });
  const truth = b.mark ? 'This brick has a mark.' : 'This brick has no mark.';
  const mine = saidBad === b.mark ? 'You got it right.' : 'You got it wrong.';
  const its = `The robot said ${bot ? `defective (${flagged} of 4 views flagged)` : 'good'}, which is ${bot === b.mark ? 'right' : 'wrong'}.`;
  $('verdict').textContent = `${truth} ${mine} ${its}`;
  $('why').textContent = bot !== b.mark ? `Why? ${WHY[b.n]}` : '';
  $('next').textContent = at + 1 < ROUNDS ? 'Next brick' : 'See the result';
  $('choice').hidden = true;
  $('result').hidden = false;
  showScore();
  $('next').focus({ preventScroll: true });
}

function finish() {
  const box = div('final'), big = document.createElement('p'), small = document.createElement('p');
  big.className = 'big';
  big.textContent = you > robot ? 'You beat the robot!' : you === robot ? 'It’s a draw!' : 'The robot wins!';
  small.textContent = `You got ${you} of ${ROUNDS}, the robot got ${robot}.` + (you > robot ? ' Now do it faster than 16 photos a second.' : '');
  box.append(big, small);
  $('views').replaceChildren(box);
  $('verdict').textContent = $('why').textContent = '';
  $('next').textContent = 'Play again';
}

$('say-good').onclick = () => answer(false);
$('say-bad').onclick = () => answer(true);
$('next').onclick = () => { at++; at < ROUNDS ? deal() : at === ROUNDS ? finish() : newGame(); };
newGame();
