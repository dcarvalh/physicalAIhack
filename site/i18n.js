// Languages. English is the text in index.html and the game text below. Each other language is one file in lang/.
// To fix a translation, edit lang/<code>.js. A key that is missing there falls back to English.
const LANGS = ['en', 'pt', 'el', 'pl'];
const I18N = {
  en: {
    game: {
      round: 'Brick {n} of {total}',
      score: 'You {you} · Robot {robot}',
      photo: 'Photo {n} of the brick',
      flagged: 'Flagged: {score} (limit {limit})',
      notFlagged: 'Not flagged: {score} (limit {limit})',
      hasMark: 'This brick has a mark.',
      noMark: 'This brick has no mark.',
      youRight: 'You got it right.',
      youWrong: 'You got it wrong.',
      botBadRight: 'The robot said defective ({k} of 4 views flagged), which is right.',
      botBadWrong: 'The robot said defective ({k} of 4 views flagged), which is wrong.',
      botGoodRight: 'The robot said good, which is right.',
      botGoodWrong: 'The robot said good, which is wrong.',
      why: 'Why? {reason}',
      thin: 'We didn’t have enough training photos of thin bricks, so their studs and openings look strange to it.',
      corner: 'The mark is a small black corner on a dark brick, and the heatmap barely reacts to it.',
      finger: 'The mark is partly behind the gripper’s finger. The heatmap sees it, but the score stays just under the limit.',
      camera: 'In the first photo it also looked at a piece of the wrist camera behind the brick.',
      reflection: 'The light reflects on the brick, and it took the reflection for a mark.',
      upsideDown: 'The brick is upside down, and we didn’t have enough training photos of that.',
      next: 'Next brick',
      seeResult: 'See the result',
      playAgain: 'Play again',
      win: 'You beat the robot!',
      draw: 'It’s a draw!',
      lose: 'The robot wins!',
      final: 'You got {you} of {total}, the robot got {robot}.',
      faster: 'Now do it faster than 16 photos a second.',
      readTime: '{n} min read',
    },
  },
};
let LANG = 'en';

// Game text in the current language, with {name} filled in from vars.
const t = (key, vars = {}) =>
  (I18N[LANG].game?.[key] ?? I18N.en.game[key]).replace(/\{(\w+)\}/g, (_, k) => vars[k]);
// A number with the current language's decimal sign, like 0.183 or 0,183.
const num = (x, digits) => x.toLocaleString(LANG, { minimumFractionDigits: digits, maximumFractionDigits: digits });

(() => {
  const root = document.documentElement;
  const meta = document.querySelector('meta[name=description]');
  // data-t replaces the text inside an element, data-ta its aria-label, data-tl an image's alt.
  const kinds = { t: null, ta: 'aria-label', tl: 'alt' };
  const targets = [];
  for (const [kind, attr] of Object.entries(kinds)) {
    document.querySelectorAll(`[data-${kind}]`).forEach(el => targets.push({ el, attr, key: el.dataset[kind] }));
  }
  // Keep the English text, so we can switch back without reloading.
  const english = I18N.en.page = { 'meta.description': meta.content };
  targets.forEach(({ el, attr, key }) => { english[key] = attr ? el.getAttribute(attr) : el.innerHTML; });

  function apply(code) {
    LANG = code;
    const page = I18N[code].page || {};
    targets.forEach(({ el, attr, key }) => {
      const text = page[key] ?? english[key];
      if (attr) el.setAttribute(attr, text); else el.innerHTML = text;
    });
    meta.content = page['meta.description'] ?? english['meta.description'];
    root.lang = code;
    document.querySelectorAll('.langs a').forEach(a => {
      if (a.dataset.lang === code) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current');
    });
    document.dispatchEvent(new Event('langchange'));
  }

  const load = code => I18N[code] ? Promise.resolve() : new Promise((done, fail) => {
    const s = Object.assign(document.createElement('script'), { src: `lang/${code}.js`, onload: done, onerror: fail });
    document.head.append(s);
  });

  // Read time of the text you see at first: the boxes that open on click don't count. About 230 words a minute.
  function readTime() {
    const words = [document.querySelector('header'), document.querySelector('main')]
      .map(el => el.innerText.split(/\s+/).filter(Boolean).length).reduce((a, b) => a + b, 0);
    document.getElementById('readtime').textContent = t('readTime', { n: Math.max(1, Math.ceil(words / 230)) });
  }

  function choose(code) {
    return load(code).then(() => apply(code), () => apply('en'))
      .finally(() => { root.classList.remove('wait'); readTime(); });
  }

  document.querySelectorAll('.langs a').forEach(a => a.addEventListener('click', e => {
    e.preventDefault();
    const code = a.dataset.lang;
    try { localStorage.setItem('lang', code); } catch {}
    const url = new URL(location.href);
    if (code === 'en') url.searchParams.delete('lang'); else url.searchParams.set('lang', code);
    history.replaceState(null, '', url);
    choose(code);
  }));

  // English unless the link asks for another language or the visitor chose one before.
  let code = new URLSearchParams(location.search).get('lang');
  if (!LANGS.includes(code)) { try { code = localStorage.getItem('lang'); } catch {} }
  choose(LANGS.includes(code) ? code : 'en');
})();
