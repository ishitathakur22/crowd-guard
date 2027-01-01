'use strict';
const $ = id => document.getElementById(id);
const clock = seconds => [Math.floor(seconds/60), Math.floor(seconds%60)]
    .map(n => String(n).padStart(2, '0')).join(':');

function replay({fps, frames}, notes) {
    if (fps !== 15 || frames.length !== 1800 || notes.length !== 8) throw Error('Incomplete results');
    const last = frames.length - 1;
    const people = frames.map(f => f[1].length);
    const peak = Math.max(...people);
    $('peaks').textContent = 'Peak per frame · ' + peak + ' people / ' +
        Math.max(...frames.map(f => f[0])) + ' vehicles';
    const x = i => (800*i/last).toFixed(2);
    $('trend').setAttribute('d', 'M0 64' + people.map((n,i) =>
        'L'+x(i)+' '+(63-60*n/peak).toFixed(1)).join('') + 'L800 64Z');
    let position = 0, playing = false, previous, drawn = -1;
    const chapters = notes.map(note => {
        const button = document.createElement('button');
        button.textContent = clock(note.captured_at);
        button.onclick = () => seek(note.captured_at * fps);
        $('chapters').append(button);
        return button;
    });

    function draw() {
        const i = Math.floor(position);
        if (drawn === i) return;
        drawn = i;
        const [vehicles, dots] = frames[i];
        $('people').textContent = dots.length;
        $('traffic').textContent = vehicles;
        $('frame').textContent = 'Frame ' + (i+1) + ' / 1800';
        $('time').textContent = clock(i===last ? 120 : i/fps) + ' / 02:00';
        $('seek').value = i;
        $('cursor').setAttribute('d','M'+x(i)+' 0v64');
        const chapter = Math.floor(i/(15*fps));
        const note = notes[chapter];
        $('stamp').textContent = clock(note.captured_at);
        $('note').textContent = note.summary;
        chapters.forEach((button,j) => button.setAttribute('aria-current', String(j===chapter)));
        const group = $('points');
        group.replaceChildren();
        for (let age = fps; age >= 0; age -= 3) {
            if (i < age) continue;
            for (const [px,py] of frames[i-age][1]) {
                const circle = document.createElementNS('http://www.w3.org/2000/svg','circle');
                circle.setAttribute('cx',px*.8);
                circle.setAttribute('cy',py*.45);
                circle.setAttribute('r',age ? 3 : 6);
                circle.setAttribute('fill','#64edcb');
                circle.setAttribute('opacity',age ? (18-age)/32 : 1);
                group.append(circle);
            }
        }
    }
    function seek(i) {
        position = i;
        previous = performance.now();
        draw();
    }
    let request;
    function pause() {
        playing = false;
        cancelAnimationFrame(request);
        $('play').textContent = position === last ? 'Play again' : 'Play replay';
    }
    function tick(now) {
        position = Math.min(last, position + Math.max(0, now-previous)*fps*Number($('speed').value)/1000);
        previous = now;
        draw();
        if (position === last) pause();
        else request = requestAnimationFrame(tick);
    }
    $('play').onclick = () => {
        if (playing) return pause();
        seek(position === last ? 0 : position);
        playing = true;
        $('play').textContent = 'Pause';
        request = requestAnimationFrame(tick);
    };
    $('seek').oninput = e => seek(Number(e.target.value));
    $('reset').onclick = () => { seek(0); pause(); };
    draw();
    $('loading').hidden = true;
    $('replay').hidden = false;
}

Promise.all(['replay.json','scenes.json'].map(async file => {
    const response = await fetch(file);
    if (!response.ok) throw Error('Missing ' + file);
    return response.json();
})).then(([data,notes]) => replay(data,notes)).catch(() => {
    $('loading').textContent = 'Replay could not load. Refresh the page or try the gate simulation below.';
});

// This illustrative queue model has no connection to the live gate engine.
let a = 0, b = 0, elapsed = 0, admitted = 0, diverted = 0;
function renderQueues() {
    for (const [gate, count] of [['a',a],['b',b]]) {
        $(gate).max = Math.max(50,a,b);
        $(gate).value = count;
        $('q'+gate).textContent = count + ' waiting';
    }
    $('decision').textContent = $('closed').checked ? 'Gate A closed. No admissions or diversions from A.' :
        !$('auto').checked ? 'Manual mode. No diversions.' :
        a >= 10 ? 'Autopilot will divert 2 arrivals per second to B.' : 'Monitoring gate A. Below threshold.';
    $('balance').textContent = elapsed+'s · '+admitted+' admitted · '+diverted+' diverted';
}
$('advance').onclick = () => {
    for (let second = 0; second < 5; second++) {
        const closed = $('closed').checked;
        const redirect = $('auto').checked && !closed && a >= 10 ? 2 : 0;
        a += 8 - redirect;
        b += 2 + redirect;
        const throughA = closed ? 0 : Math.min(a,6);
        const throughB = Math.min(b,6);
        a -= throughA;
        b -= throughB;
        admitted += throughA + throughB;
        diverted += redirect;
        elapsed++;
    }
    renderQueues();
};
$('clear').onclick = () => {
    a = b = elapsed = admitted = diverted = 0;
    $('auto').checked = true;
    $('closed').checked = false;
    renderQueues();
};
$('closed').onchange = $('auto').onchange = renderQueues;
renderQueues();
