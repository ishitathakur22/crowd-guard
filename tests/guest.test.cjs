const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const dir = path.join(__dirname, '..', 'guest');
const read = name => fs.readFileSync(path.join(dir, name), 'utf8');
const html = read('index.html');

test('publish only static guest results and no external dependencies', () => {
    const files = ['guest.css','guest.js','index.html','replay.json','scenes.json'];
    assert.deepEqual(fs.readdirSync(dir).sort(), files);
    for (const name of files) {
        assert.equal(fs.lstatSync(path.join(dir,name)).isFile(), true);
        assert.doesNotMatch(read(name), /modal\.run|modal\.com|LOGIN_SHA256|password|\/api\/|WebSocket|file:\/\/|[A-Z]:\\/i);
    }
    assert.match(html, /connect-src 'self'/);
    assert.doesNotMatch(html, /<(form|video|iframe)|type="file"/);
});

test('Shibuya recording has complete positions, timestamps and counts', () => {
    const {sha256,fps,frames} = JSON.parse(read('replay.json'));
    assert.equal(sha256,'4803d4c19e97ccfcc12b179beb349f1390aa02680d14acc87828576eecac23f5');
    assert.equal(fps,15);
    assert.equal(frames.length,1800);
    for (const [count,people] of frames) {
        assert.ok(Number.isInteger(count) && count >= 0);
        for (const point of people) {
            assert.equal(point.length,2);
            assert.ok(point.every(n => Number.isInteger(n) && n >= 0 && n <= 1000));
        }
    }
    const notes = JSON.parse(read('scenes.json'));
    assert.deepEqual(notes.map(n=>n.captured_at),[0,15,30,45,60,75,90,105]);
    assert.ok(notes.every(n=>n.summary && Object.keys(n).length === 2));
});

test('offline guest controls, replay timeline and closed gate safety', async () => {
    function element() {
        return {children:[], setAttribute(k,v){this[k]=v}, append(n){this.children.push(n)},
            replaceChildren(){this.children=[]}};
    }
    const el = Object.fromEntries(Array.from(html.matchAll(/ id="([^"]+)"/g), m=>[m[1],element()]));
    el.auto.checked = true;
    el.speed.value = '1';
    const requests = [];
    let next;
    vm.runInNewContext(read('guest.js'), {
        document:{getElementById:id=>el[id], createElement:element, createElementNS:element},
        performance:{now:()=>0}, requestAnimationFrame:cb=>{next=cb}, cancelAnimationFrame:()=>{},
        fetch:async file=>{
            requests.push(file);
            return {ok:true,json:()=>JSON.parse(read(file))};
        }
    });
    await new Promise(resolve=>setImmediate(resolve));
    assert.deepEqual(requests,['replay.json','scenes.json']);
    assert.equal(el.replay.hidden,false);
    assert.equal(el.chapters.children.length,8);
    el.play.onclick();
    next(1000);
    assert.equal(el.seek.value,15);
    el.speed.value='4';
    next(2000);
    assert.equal(el.seek.value,75);
    el.chapters.children[7].onclick();
    assert.equal(el.stamp.textContent,'01:45');
    el.seek.oninput({target:{value:'1799'}});
    next(3000);
    assert.equal(el.play.textContent,'Play again');
    el.reset.onclick();
    assert.equal(el.seek.value,0);
    el.advance.onclick();
    el.advance.onclick();
    assert.equal(el.a.value,10);
    assert.match(el.balance.textContent,/10 diverted$/);
    el.closed.checked=true;
    el.advance.onclick();
    assert.equal(el.a.value,50);
    assert.match(el.balance.textContent,/10 diverted$/);
    el.clear.onclick();
    el.auto.checked=false;
    el.advance.onclick();
    el.advance.onclick();
    assert.equal(el.a.value,20);
    assert.match(el.balance.textContent,/0 diverted$/);
});
