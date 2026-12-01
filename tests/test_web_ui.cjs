// Exercise model switching and rendering without a browser dependency.
const fs = require('fs'), vm = require('vm'), assert = require('assert');
class Element {
  constructor() { this.children=[]; this.events={}; this.value=''; this.classList={toggle(){},add(){},remove(){}}; }
  addEventListener(name, handler) { this.events[name]=handler; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children=items; }
  setAttribute() {}
  querySelector() { return new Element(); }
  getContext() { return {drawImage(){}}; }
}
const ids=[...fs.readFileSync('web/index.html','utf8').matchAll(/id="([^"]+)"/g)].map(m=>m[1]);
const elements=Object.fromEntries(ids.map(id=>[id,new Element()]));
elements.model.value='clip'; elements.confidence.value='40';
const base={original_image:'data:image/jpeg;base64,',width:100,height:100,original_width:100,original_height:100,elapsed_ms:100};
const clip={...base,model:'CLIP ViT-B/32',analysis_type:'classification',predictions:Array.from({length:42},(_,i)=>({tile:'1s',name:'1 bamboo',score:.02}))};
const yolo={...base,model:'AR-Mahjong YOLOv8n',analysis_type:'detection',annotated_image:'data:image/jpeg;base64,',detections:[{tile:'4S',name:'Winter',confidence:.8606,xyxy:[0,0,80,80]}]};
const browserWindow = new Element();
const context=vm.createContext({document:{getElementById:id=>{assert(elements[id],id);return elements[id];},createElement:()=>new Element()},window:browserWindow,Image:class{async decode(){}},Blob,URL,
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
 elements['hand-jin'].value='1p'; elements['hand-source'].value='discard';
 elements['hand-source'].events.change();
 assert.equal(elements['hand-status'].textContent,'Win · Discard win');
 const correction = elements['hand-review'].children[0].children.at(-1);
 assert.equal(correction.value,'1m');
 correction.value='9s'; correction.onchange();
 assert.equal(elements['hand-status'].textContent,'Not Win');
 correction.value='1m'; correction.onchange();
 assert.equal(elements['hand-status'].textContent,'Win · Discard win');
 assert.match(elements['hand-score'].textContent,/Total payout 9 points/);
 elements['hand-source'].value='draw'; elements['hand-source'].events.change();
 assert.match(elements['hand-score'].textContent,/Total payout 18 points/);
 yolo.detections[0].confidence = .92;
 await elements.file.events.change({target:{files:[{name:'winning.jpg',type:'image/jpeg',size:100}]}});
 assert.equal(elements['hand-jin'].value,'');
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
 assert.match(elements['hand-counts'].textContent,/17 tiles in the reading · 12 suited · 5 money/);
 assert.match(elements['hand-counts'].textContent,/3 × Green dragon, 2 × East wind/);
 assert.match(elements['hand-message'].textContent,/5 more suited tiles/);
 const dots = '1p 1p 2p 2p 2p 3p 4p 5p 4p 5p 6p 9p 9p 9p'.split(' ');
 yolo.detections = dots.map(tile => ({tile,confidence:.95,xyxy:[0,0,80,80]}));
 await elements.file.events.change({target:{files:[{name:'dots.jpg',type:'image/jpeg',size:100}]}});
 assert.equal(elements['active-rules'].textContent,'14-tile Mahjong');
 assert.equal(elements['hand-status'].textContent,'Win · Four sets and a pair');
 const highConfidence = elements['hand-review'].children[1].children.at(-1);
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
 assert.equal(elements['hand-status'].textContent,'Not Win');
 assert.match(elements['hand-counts'].textContent,/14 tiles in the reading · 10 suited · 4 honors · 0 bonus/);
 assert.match(elements['hand-reading'].textContent,/Model flagged 6 low-confidence/);
 assert(elements['fuzhou-controls'].hidden);
 assert.equal(elements['hand-review'].children.length,14);
 elements['hand-rules'].value='17'; elements['hand-rules'].events.change();
 assert.equal(elements['fuzhou-controls'].hidden,false);
 elements['hand-rules'].value='auto'; elements['hand-rules'].events.change();
 assert.equal(elements['active-rules'].textContent,'14-tile Mahjong');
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
 const third = elements['hand-review'].children[2].children.at(-1);
 assert.equal(third.value,'3p');
 third.value='9m'; third.onchange();
 assert.equal(elements['hand-codes'].value,'1p 2p 9m 4s 5s 6s');
 const naturalRack = '1p 2p 3p 4p 5p 6p 7p 8p 9p 2s 3s 4s 5s 5s 6m 7m 8m'.split(' ');
 yolo.detections = naturalRack.map((tile,i) => ({tile,confidence:.91,xyxy:[30*i,0,30*i+29,45]}));
 Object.assign(yolo.detections[6], {tile:'6p',mark_reading:'7p'});
 await elements.file.events.change({target:{files:[{name:'natural-rack.png',type:'image/png',size:100}]}});
 assert.equal(elements['hand-jin'].value,'');
 assert.equal(elements['hand-status'].textContent,'Win');
 assert.match(elements['hand-message'].textContent,/no Jin needed/);
 console.log('Automatic upload verdict, model switching, CLIP ranking, and YOLO rendering passed.');
})().catch(e=>{console.error(e);process.exitCode=1;});
