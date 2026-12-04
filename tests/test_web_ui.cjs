// Exercise model switching and rendering without a browser dependency.
const fs = require('fs'), vm = require('vm'), assert = require('assert');
class Element {
  constructor() { this.children=[]; this.events={}; this.value=''; this.classList={toggle(){},add(){},remove(){}}; }
  addEventListener(name, handler) { this.events[name]=handler; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children=items; }
  setAttribute() {}
  focus() {}
  querySelector() { return new Element(); }
  toDataURL() { return 'data:image/jpeg;base64,AA=='; }
  getContext() { return {drawImage(){}}; }
}
const ids=[...fs.readFileSync('web/index.html','utf8').matchAll(/id="([^"]+)"/g)].map(m=>m[1]);
const elements=Object.fromEntries(ids.map(id=>[id,new Element()]));
elements.model.value='clip'; elements.confidence.value='40';
const base={original_image:'data:image/jpeg;base64,',width:100,height:100,original_width:100,original_height:100,elapsed_ms:100};
const clip={...base,model:'CLIP ViT-B/32',analysis_type:'classification',predictions:Array.from({length:42},(_,i)=>({tile:'1s',name:'1 bamboo',score:.02}))};
const yolo={...base,model:'AR-Mahjong YOLOv8n',analysis_type:'detection',annotated_image:'data:image/jpeg;base64,AQ==',detections:[{tile:'4S',name:'Winter',confidence:.8606,xyxy:[0,0,80,80]}]};
const browserWindow = new Element();
const saved = new Map();
const localStorage = {
  get length(){return saved.size;}, key(i){return Array.from(saved.keys())[i];},
  getItem(key){return saved.get(key);}, setItem(key,value){saved.set(key,value);},
  removeItem(key){saved.delete(key);}
};
const context=vm.createContext({localStorage,document:{getElementById:id=>{assert(elements[id],id);return elements[id];},createElement:()=>new Element()},window:browserWindow,Image:class{async decode(){}},Blob,URL,
 fetch:async url=>({ok:true,json:async()=>url==='/api/prepare'?base:url.includes('model=clip')?clip:yolo})});
vm.runInContext(fs.readFileSync('web/fuzhou.js','utf8'),context);
vm.runInContext(fs.readFileSync('web/app.js','utf8'),context);
const readRecognition = vm.runInContext('readRecognition',context);
const detectionReview = readRecognition({detections:[
  {tile:'0m',confidence:.7},{tile:'4s',confidence:.69},{tile:'1z'},{tile:'UNKNOWN',confidence:1}
]});
assert.equal(detectionReview[0].tile,'5m');
assert.deepEqual(Array.from(detectionReview, p => p.review),[false,true,true,true]);
assert.equal(readRecognition(clip).length,1);
(async()=>{
 await vm.runInContext("selectFile({name:'tile.heic',type:'image/heic',size:100})",context);
 assert.equal(elements.tiles.children.length,5);
 assert.equal(elements['result-title'].textContent,'1 bamboo');
 assert(elements['download-image'].hidden);
 assert(!elements['hand-panel'].hidden);
 assert.equal(elements['hand-review'].children.length, 1);
 assert.equal(elements['hand-status'].textContent, 'Insufficient Tiles');
 assert(elements['annotated-tab'].disabled);
 assert(elements['score-note'].textContent.includes('relative softmax'));
 elements.model.value='yolo'; elements.model.events.change();
 assert(elements.results.hidden);
 assert(elements['hand-panel'].hidden);
 await elements.analyze.onclick();
 assert.equal(elements['result-title'].textContent,'Winter');
 assert.equal(elements.tiles.children.length,1);
 assert(!elements['download-image'].hidden);
 assert(!elements['annotated-tab'].disabled);
 const codes = '1m 2m 3m 4m 5m 6m 7p 8p 9p 2s 2s 2s 3s 4s 5s 9m 9m'.split(' ');
 yolo.detections = codes.map((tile,i) => ({tile,confidence:i ? .92 : .5,xyxy:[0,0,80,80]}));
 await elements.analyze.onclick();
 assert.equal(elements['hand-status'].textContent,'Win');
 const groups = elements['winning-groups'].children;
 assert.equal(groups.length,6);
 assert.deepEqual(groups.map(group => group.children[0].textContent).sort(), ['Chi','Chi','Chi','Chi','Pair','Pong']);
 const renderedNames = groups.flatMap(group => group.children.slice(1).map(tile => tile.children.at(-1).textContent));
 assert.deepEqual(renderedNames.sort(), [
   '1 character','2 characters','3 characters','4 characters','5 characters','6 characters',
   '7 dots','8 dots','9 dots','2 bamboo','2 bamboo','2 bamboo',
   '3 bamboo','4 bamboo','5 bamboo','9 characters','9 characters'
 ].sort());
 const correction = elements['hand-review'].children[0].children[0].children.at(-1);
 assert.equal(correction.value,'1m');
 correction.value='9s'; correction.onchange();
 assert(elements['winning-hand'].hidden);
 correction.value='1m'; correction.onchange();
 assert.equal(elements['hand-status'].textContent,'Win');
 yolo.detections[0].confidence = .92;
 await elements.file.events.change({target:{files:[{name:'winning.jpg',type:'image/jpeg',size:100}]}});
 assert.equal(vm.runInContext('handJin',context),'');
 assert.equal(elements['hand-status'].textContent,'Win');
 assert.equal(elements['hand-score'].textContent,'');
 const printed = '1m 2m 2m 2m 3m 4m 4m 5m 5m 6m 6m 3p 4p 5p 5s 6s 7s'.split(' ');
 yolo.detections = [];
 yolo.printed_hand = {tiles:printed, source:'Printed hand and set diagram', review:false};
 await elements.file.events.change({target:{files:[{name:'cropped.png',type:'image/png',size:100}]}});
 assert.equal(elements['hand-status'].textContent,'Win');
 assert.equal(elements['hand-codes'].value.split(' ').length,17);
 yolo.printed_hand.review = true;
 await elements.analyze.onclick();
 assert.equal(elements['hand-status'].textContent,'Win');
 elements['apply-hand'].onclick();
 assert.equal(elements['hand-status'].textContent,'Win');
 elements['hand-codes'].value = '1s 2s';
 elements['apply-hand'].onclick();
 assert.equal(elements['hand-status'].textContent,'Insufficient Tiles');
 delete yolo.printed_hand;
 const withHonors = '5p 5p 6p 3s 7s 9s 1m 2m 3m 6z 6z 6z 7m 8m 9m 1z 1z'.split(' ');
 yolo.detections = withHonors.map(tile => ({tile,confidence:.95,xyxy:[0,0,80,80]}));
 await elements.file.events.change({target:{files:[{name:'hand.jpg',type:'image/jpeg',size:100}]}});
 assert.equal(elements['hand-status'].textContent,'Insufficient Tiles');
 assert.match(elements['hand-counts'].textContent,/17 tiles in the reading · 12 suited · 5 excluded/);
 assert.match(elements['hand-counts'].textContent,/3 × Green dragon, 2 × East wind/);
 assert.match(elements['hand-message'].textContent,/2 more playing tiles/);
 const dots = '1p 1p 2p 2p 2p 3p 4p 5p 4p 5p 6p 9p 9p 9p'.split(' ');
 yolo.detections = dots.map(tile => ({tile,confidence:.95,xyxy:[0,0,80,80]}));
 await elements.file.events.change({target:{files:[{name:'dots.jpg',type:'image/jpeg',size:100}]}});
 assert.equal(elements['active-rules'].textContent,'14-tile Mahjong');
 assert.equal(elements['hand-status'].textContent,'Win · Four sets and a pair');
 elements['hand-codes'].value = dots.concat(['1z','6z','7z','1F','4S']).join(' ');
 elements['apply-hand'].onclick();
 assert.equal(elements['active-rules'].textContent,'14-tile Mahjong');
 assert.equal(elements['hand-status'].textContent,'Win · Four sets and a pair');
 assert.match(elements['hand-counts'].textContent,/14 suited · 5 excluded/);
 const highConfidence = elements['hand-review'].children[1].children[0].children.at(-1);
 highConfidence.value='8s'; highConfidence.onchange();
 assert.equal(elements['hand-status'].textContent,'Not Win');
 assert.equal(elements['hand-codes'].value.split(' ')[1],'8s');
 highConfidence.value='1p'; highConfidence.onchange();
 assert.equal(elements['hand-status'].textContent,'Win · Four sets and a pair');
 elements['hand-codes'].value = dots.slice(1).join(' ');
 elements['apply-hand'].onclick();
 assert.equal(elements['active-rules'].textContent,'14-tile Mahjong');
 assert.match(elements['hand-message'].textContent,/1 more playing tile/);
 assert.equal(elements['hand-review'].children.length,13);
 yolo.detections = '7z 6z 5z 2p 3p 8p 4p 2z 5p 6p 1m 9p 7p 8p'.split(' ').map((tile,i) =>
   ({tile,confidence:[0,1,2,5,10,11].includes(i) ? .5 : .95,xyxy:[0,0,80,80]}));
 await elements.file.events.change({target:{files:[{name:'partial.jpg',type:'image/jpeg',size:100}]}});
 assert.equal(elements['active-rules'].textContent,'14-tile Mahjong');
 assert.equal(elements['hand-status'].textContent,'Insufficient Tiles');
 assert.match(elements['hand-counts'].textContent,/14 tiles in the reading · 10 suited · 4 excluded/);
 assert.match(elements['hand-reading'].textContent,/Model flagged 6 low-confidence/);
 assert(elements['fuzhou-controls'].hidden);
 assert.equal(elements['hand-review'].children.length,14);
 elements['hand-rules'].value='17'; elements['hand-rules'].events.change();
 assert.equal(elements['fuzhou-controls'].hidden,false);
 elements['hand-rules'].value='auto'; elements['hand-rules'].events.change();
 assert.equal(elements['active-rules'].textContent,'14-tile Mahjong');
 elements['hand-rules'].value='14-honors'; elements['hand-rules'].events.change();
 elements['hand-codes'].value = '7z 8m 9m 1p 2p 3p 2s 2s 2s 5z 5z 5z 1z 1z';
 elements['apply-hand'].onclick();
 assert.equal(elements['hand-status'].textContent,'Not Win');
 assert.equal(elements['fourteen-controls'].hidden,false);
 elements['fourteen-joker'].value='7z'; elements['fourteen-joker'].events.change();
 assert.equal(elements['hand-status'].textContent,'Win · Four sets and a pair');
 elements['fourteen-joker'].value=''; elements['fourteen-joker'].events.change();
 elements['hand-codes'].value = elements['hand-codes'].value.replace('7z','J');
 elements['apply-hand'].onclick();
 assert.equal(elements['hand-status'].textContent,'Win · Four sets and a pair');
 assert.match(elements['hand-counts'].textContent,/1 printed joker/);
 // A manual choice applies to one photo. Each subsequent upload chooses again.
 for (const [manual, tiles, expected] of [['17', dots, '14-tile Mahjong'], ['14', codes, 'Fuzhou · 17 playing tiles']]) {
   elements['hand-rules'].value = manual;
   elements['hand-rules'].events.change();
   yolo.detections = tiles.map(tile => ({tile, confidence:.85, xyxy:[0,0,80,80]}));
   await elements.file.events.change({target:{files:[{name:'next.jpg',type:'image/jpeg',size:100}]}});
   assert.equal(elements['hand-rules'].value,'auto');
   assert.equal(elements['active-rules'].textContent,expected);
   assert.equal(elements['auto-rules-option'].textContent,'Automatic · ' + expected);
   assert.equal(elements['fuzhou-controls'].hidden,tiles.length === 14);
   assert.match(elements['hand-status'].textContent,/^Win/);
 }
 const screenshot = {name:'clipboard.png',type:'image/png',size:256};
 for (const clipboardData of [
   {files:[screenshot]}, {items:[{kind:'file',type:'image/png',getAsFile:()=>screenshot}]}
 ]) {
   let handled = false;
   await browserWindow.events.paste({clipboardData,preventDefault(){handled=true;}});
   assert(handled);
   assert.match(elements.filename.textContent,/clipboard.png/);
   assert.match(elements['hand-status'].textContent,/^Win/);
 }
 browserWindow.events.paste({clipboardData:{items:[{kind:'string',type:'text/plain'}]},
   preventDefault(){assert.fail('Text paste should use normal browser behavior');}});
 // Detections arrive scrambled; both the editor and crop cards follow the same rack.
 yolo.detections = [[100,12,'3p'],[46,87,'5s'],[0,24,'1p'],[94,80,'6s'],[52,18,'2p'],[0,91,'4s']]
   .map(([x,y,tile]) => ({tile,confidence:.91,xyxy:[x,y,x+40,y+58]}));
 await elements.analyze.onclick();
 assert.equal(elements['hand-codes'].value,'1p 2p 3p 4s 5s 6s');
 const third = elements['hand-review'].children[2].children[0].children.at(-1);
 assert.equal(third.value,'3p');
 third.value='9m'; third.onchange();
 assert.equal(elements['hand-codes'].value,'1p 2p 9m 4s 5s 6s');
 const naturalRack = '1p 2p 3p 4p 5p 6p 7p 8p 9p 2s 3s 4s 5s 5s 6m 7m 8m'.split(' ');
 yolo.detections = naturalRack.map((tile,i) => ({tile,confidence:.91,xyxy:[30*i,0,30*i+29,45]}));
 Object.assign(yolo.detections[6], {tile:'6p',mark_reading:'7p'});
 await elements.file.events.change({target:{files:[{name:'natural-rack.png',type:'image/png',size:100}]}});
 assert.equal(vm.runInContext('handJin',context),'');
 assert.equal(elements['hand-status'].textContent,'Win');
 assert.match(elements['hand-message'].textContent,/no Jin needed/);
  // The indicator is a separate YOLO request, never part of the hand inventory.
  const rackDetections = yolo.detections;
  const rackCodes = elements['hand-codes'].value;
  const indicatorFile = {name:'jin.jpg',type:'image/jpeg',size:100};
  const detectIndicator = () => elements['jin-photo'].events.change({target:{files:[indicatorFile]}});
  yolo.detections = [{tile:'9m',confidence:.95}];
  await detectIndicator();
  assert.equal(vm.runInContext('handJin',context),'9m');
  assert.match(elements['jin-photo-status'].textContent,/Detected Jin/);
  assert.equal(elements['hand-codes'].value,rackCodes);
  assert.equal(elements['hand-review'].children.length,17);
  yolo.detections = [{tile:'9m',confidence:.5}];
  await detectIndicator();
  assert.equal(vm.runInContext('handJin',context),'');
  assert.match(elements['jin-photo-status'].textContent,/Uncertain Jin/);
  yolo.detections = [{tile:'9m',confidence:.95},{tile:'1p',confidence:.9}];
  await detectIndicator();
  assert.equal(vm.runInContext('handJin',context),'');
  assert.match(elements['jin-photo-status'].textContent,/Exactly one/);
  yolo.detections = [{tile:'7z',confidence:.95}];
  await detectIndicator();
  assert.equal(vm.runInContext('handJin',context),'');
  assert.match(elements['jin-photo-status'].textContent,/only suited/);
  yolo.detections = [];
  await detectIndicator();
  assert.equal(vm.runInContext('handJin',context),'');
  assert.match(elements['jin-photo-status'].textContent,/Exactly one/);
  yolo.detections = [{tile:'0p',confidence:.95}];
  await detectIndicator();
  assert.equal(vm.runInContext('handJin',context),'5p');
  yolo.detections = [{tile:'9m'}];
  await detectIndicator();
  assert.equal(vm.runInContext('handJin',context),'');
  assert.match(elements['jin-photo-status'].textContent,/Uncertain Jin/);
  yolo.detections = [{tile:'9m',confidence:.95,mark_reading:'8m'}];
  await detectIndicator();
  assert.equal(vm.runInContext('handJin',context),'');
  assert.match(elements['jin-photo-status'].textContent,/Uncertain Jin/);
  // A late result after switching rules cannot change Jin.
  const pendingMode = detectIndicator();
  elements['hand-rules'].value='14';
  elements['hand-rules'].events.change();
  await pendingMode;
  assert.equal(vm.runInContext('handJin',context),'');
  assert.equal(elements['jin-photo-status'].textContent,'');
  elements['hand-rules'].value='17';
  elements['hand-rules'].events.change();
  elements['hand-rules'].value='auto';
  elements['hand-rules'].events.change();
  // Confirm that a Jin-dependent hand changes from possible to win, or not win,
  // while preserving the hand itself and using the same rule checker.
  const wildcardRack = naturalRack.slice(0,-1).concat('9m');
  elements['hand-codes'].value = wildcardRack.join(' ');
  elements['apply-hand'].onclick();
  assert.equal(elements['hand-status'].textContent,'Possible Win');
  yolo.detections = [{tile:'9m',confidence:.95}];
  await detectIndicator();
  assert.equal(elements['hand-status'].textContent,'Win');
  assert.equal(elements['hand-codes'].value,wildcardRack.join(' '));
  const captions = elements['winning-groups'].children.flatMap(group =>
    group.children.slice(1).map(tile => tile.children.at(-1).textContent));
  assert.deepEqual(captions.filter(name => name.includes('Jin')), ['9 characters (Jin) · represents 5 characters']);
  yolo.detections = [{tile:'1m',confidence:.95}];
  await detectIndicator();
  assert.equal(elements['hand-status'].textContent,'Not Win');
  yolo.detections = rackDetections;
  await elements.file.events.change({target:{files:[{name:'natural-rack.png',type:'image/png',size:100}]}});
  assert.equal(vm.runInContext('handJin',context),'');
  assert.equal(elements['jin-photo-status'].textContent,'');
  assert.equal(elements['hand-status'].textContent,'Win');
 const row = elements['hand-review'];
 row.children[4].children[1].onclick();
 assert.equal(row.children.length, 16);
 assert.equal(elements['hand-status'].textContent,'Insufficient Tiles');
 const remaining = naturalRack.filter((_, i) => i !== 4);
 assert.equal(elements['hand-codes'].value, remaining.join(' '));
 assert.equal(row.children[4].children[0].children.at(-1).value, '6p');
 while (row.children.length) row.children[0].children[1].onclick();
 assert.equal(elements['hand-codes'].value, '');
 assert(elements['tile-editor'].hidden);
 const totalSaved = saved.size;
 elements['hand-codes'].value = '2p 3s 4m';
 elements['apply-hand'].onclick();
 assert.equal(saved.size,totalSaved+1);
 const last = JSON.parse(Array.from(saved.values()).at(-1));
 assert.deepEqual(last.tiles,['2p','3s','4m']);
 const reopen = elements['history-list'].children.find(row => row.children[0].children[1].textContent.includes('3 tiles') &&
   row.children[0].children[1].textContent.startsWith(last.name));
 reopen.children[0].onclick();
 assert.equal(elements['hand-codes'].value,'2p 3s 4m');
 assert.equal(elements['preview-image'].src,last.image);
 assert.equal(last.markedImage,yolo.annotated_image);
 assert.equal(elements['annotated-tab'].disabled,false);
 elements['annotated-tab'].onclick();
 assert.equal(elements['preview-image'].src,yolo.annotated_image);
 elements['original-tab'].onclick();
 assert.equal(elements['preview-image'].src,last.image);
 vm.runInContext('openSubmission',context)({...last,markedImage:undefined});
 assert.equal(elements['annotated-tab'].disabled,true);
 reopen.children[1].onclick();
 assert(!saved.has(last.id));
 console.log('Automatic upload verdict, model switching, CLIP ranking, and YOLO rendering passed.');
})().catch(e=>{console.error(e);process.exitCode=1;});
