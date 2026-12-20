from pathlib import Path
import json,csv,random,hashlib,re,unicodedata as ud
from collections import Counter,defaultdict
from bisect import bisect_left
from rapidfuzz import fuzz,process
import numpy as np
DATA=Path(__file__).resolve().parent.parent
def norm(x):return ''.join(ud.normalize('NFC',x).split())
def key(x):return ''.join(c for c in norm(x) if not ud.category(c).startswith('P')).replace('\u53f0','\u81fa')
def raw(name):return ['']+[norm(x) for x in next((DATA/'raw').rglob(name+'.txt')).read_text(encoding='utf-8-sig').splitlines()]
def read(p):return list(map(json.loads,p.open(encoding='utf8')))
z=raw('\u539f\u59cb\u83ef\u8a9e')
t=raw('\u81ea\u52d5\u6a19\u4eba\u5de5\u6539\u6f22\u5b57')
groups=[0]
for i,x in enumerate(z[1:],1):groups.append(i if x.endswith('\u5831\u5c0e') else groups[-1])
test=read(DATA/'splits/test.jsonl')
old=test.copy()
used=set()
for folder in ['splits','reconstructed','reconstructed_v3']:
 for name in ['development','example_pool']:
  rows=read(DATA/f'{folder}/{name}.jsonl')
  old.extend(rows)
  for r in rows:used.update(r.get('original_pair_ids',[r['id']]))
for file in (DATA/'splits').glob('*review_log*.csv'):
 for r in csv.DictReader(file.open(encoding='utf-8-sig')):
  if r.get('pair_id'):used.add(int(r['pair_id']))
def grams(x):return {x[i:i+10] for i in range(len(x)-9)}
def xy(r):return r['source_zh'],r['target_nan']
def keys(r):return tuple(map(key,xy(r)))
def chunks(r):return set.union(*(grams(v) for v in keys(r)))
blocked={0}|{groups[i] for i in used}
taken=set().union(*map(chunks,old))
articles=defaultdict(list)
for i in range(1,len(z)):articles[groups[i]].append(i)
for g,ids in articles.items():
 if g not in blocked and any(grams(key(''.join(v[i] for i in ids)))&taken for v in (z,t)):blocked.add(g)
limits=[20,40,60,80,100]
def bucket(r):return bisect_left(limits,len(norm(r['source_zh'])))
end=('\u3002','\uff01','\uff1f')

# Frozen adjudication, with one-based inclusive raw line ranges.
# Initial sampling: seed 20261219, lengths from original Test x3. Prefer whole
# sentences; same-group adjacent sentences for long bins and standalone endings
# for shortages. Review aligned edits and context. For replacements rank by
# uncommon edit fraction, length error and group reuse. Second pass adds
# lower-overlap pairs (ratio <=72) after review. No model outputs used.
# Replay final decisions rather than repeating subjective selection.
ranges = [
    (21230, 21230, 21231),
    (25138, 25138, 25138),
    (29631, 29631, 29631),
    (29744, 29744, 29744),
    (34977, 34977, 34978),
    (42515, 42515, 42516),
    (37010, 37010, 37010),
    (49640, 49640, 49640),
    (23229, 23229, 23229),
    (52934, 52934, 52934),
    (24642, 24642, 24642),
    (49938, 49938, 49939),
    (49940, 49940, 49941),
    (62666, 62666, 62666),
    (31334, 31334, 31334),
    (26405, 26405, 26405),
    (28680, 28680, 28680),
    (17870, 17870, 17870),
    (8675, 8675, 8675),
    (43277, 43277, 43277),
    (117545, 17545, 17560),
    (128062, 28062, 28076),
    (122500, 22500, 22512),
    (248980, 48980, 48989),
    (252151, 52151, 52160),
    (31280, 31280, 31289),
    (147746, 47746, 47751),
    (151838, 51838, 51844),
    (16143, 16143, 16149),
    (24218, 24218, 24223),
    (24836, 24836, 24842),
    (25593, 25593, 25598),
    (24305, 24305, 24309),
    (33012, 33012, 33015),
    (40811, 40811, 40815),
    (32428, 32428, 32431),
    (16544, 16544, 16547),
    (19605, 19605, 19609),
    (31944, 31944, 31948),
    (24742, 24742, 24747),
    (52135, 52135, 52139),
    (23744, 23744, 23748),
    (31972, 31972, 31976),
    (45107, 45107, 45110),
    (24226, 24226, 24229),
    (41317, 41317, 41321),
    (18893, 18893, 18895),
    (20805, 20805, 20809),
    (49854, 49854, 49857),
    (22785, 22785, 22788),
    (25784, 25784, 25788),
    (23153, 23153, 23156),
    (47492, 47492, 47495),
    (50645, 50645, 50649),
    (37862, 37862, 37865),
    (46694, 46694, 46697),
    (50533, 50533, 50536),
    (18055, 18055, 18058),
    (56971, 56971, 56974),
    (42703, 42703, 42706),
    (17443, 17443, 17447),
    (29900, 29900, 29902),
    (32209, 32209, 32212),
    (15696, 15696, 15699),
    (22573, 22573, 22575),
    (25093, 25093, 25096),
    (16482, 16482, 16484),
    (22703, 22703, 22706),
    (47395, 47395, 47397),
    (33517, 33517, 33519),
    (27353, 27353, 27355),
    (28487, 28487, 28489),
    (24611, 24611, 24613),
    (20791, 20791, 20793),
    (24425, 24425, 24427),
    (21011, 21011, 21013),
    (16828, 16828, 16830),
    (21676, 21676, 21678),
    (21637, 21637, 21638),
    (18621, 18621, 18622),
    (31031, 31031, 31032),
    (10683, 10683, 10684),
    (25672, 25672, 25673),
    (25724, 25724, 25725),
    (36145, 36145, 36147),
    (56929, 56929, 56931),
    (54611, 54611, 54613),
    (54436, 54436, 54438),
    (34998, 34998, 34999),
    (32992, 32992, 32993),
    (16673, 16673, 16674),
    (37849, 37849, 37850),
    (21403, 21403, 21404),
    (56350, 56350, 56351),
    (17530, 17530, 17532),
    (31307, 31307, 31308),
    (18722, 18722, 18723),
    (56951, 56951, 56952),
    (16132, 16132, 16133),
    (51793, 51793, 51794),
    (41875, 41875, 41877),
    (43289, 43289, 43291),
    (50643, 50643, 50644),
    (48691, 48691, 48692),
    (46705, 46705, 46706),
    (55115, 55115, 55116),
    (47758, 47758, 47760),
    (37301, 37301, 37302),
    (47501, 47501, 47502),
    (49858, 49858, 49859),
    (40816, 40816, 40817),
    (43363, 43363, 43364),
    (28055, 28055, 28056),
    (44237, 44237, 44238),
    (1496, 1496, 1497),
    (35988, 35988, 35989),
    (51902, 51902, 51903),
    (50546, 50546, 50547),
    (33515, 33515, 33516),
    (47373, 47373, 47374),
    (43923, 43923, 43924),
    (59256, 59256, 59257),
    (25083, 25083, 25084),
    (43296, 43296, 43297),
    (22576, 22576, 22577),
    (27350, 27350, 27352),
    (41304, 41304, 41306),
    (62679, 62679, 62680),
    (51835, 51835, 51837),
    (37262, 37262, 37264),
    (48997, 48997, 48999),
    (50561, 50561, 50563),
    (41973, 41973, 41975),
    (24752, 24752, 24754),
    (49866, 49866, 49868),
    (45086, 45086, 45088),
    (42533, 42533, 42535),
    (32425, 32425, 32427),
    (15689, 15689, 15692),
    (32365, 32365, 32367),
    (16869, 16869, 16871),
    (20810, 20810, 20812),
    (37011, 37011, 37013),
    (33360, 33360, 33360),
    (52675, 52675, 52675),
    (20695, 20695, 20695),
    (18715, 18715, 18715),
    (17765, 17765, 17765),
    (6679, 6679, 6679),
    (27053, 27053, 27053),
    (54441, 54441, 54441),
    (15792, 15792, 15792),
    (15348, 15348, 15348),
    (34476, 34476, 34476),
    (18432, 18432, 18432),
    (22801, 22801, 22815),
    (124077, 24077, 24090),
    (103532, 3532, 3545),
    (26568, 26568, 26578),
    (28498, 28498, 28505),
    (20815, 20815, 20823),
    (141561, 41561, 41570),
    (19353, 19353, 19359),
    (17434, 17434, 17442),
    (31158, 31158, 31165),
    (150569, 50569, 50577),
    (4575, 4575, 4583),
    (21966, 21966, 21973),
    (29578, 29578, 29583),
    (32727, 32727, 32732),
    (156055, 56055, 56061),
    (23121, 23121, 23126),
    (1470, 1470, 1474),
    (28370, 28370, 28375),
    (20649, 20649, 20654),
    (24735, 24735, 24741),
    (29549, 29549, 29553),
    (20222, 20222, 20226),
    (38967, 38967, 38972),
    (16523, 16523, 16528),
    (15676, 15676, 15678),
    (26390, 26390, 26395),
    (39109, 39109, 39113),
    (28363, 28363, 28367),
    (31320, 31320, 31323),
    (29949, 29949, 29953),
    (23593, 23593, 23596),
    (37298, 37298, 37300),
    (16707, 16707, 16711),
    (20696, 20696, 20699),
    (17629, 17629, 17632),
    (36364, 36364, 36367),
    (30621, 30621, 30623),
    (27107, 27107, 27110),
    (41878, 41878, 41882),
    (19048, 19048, 19051),
    (17358, 17358, 17362),
    (43383, 43383, 43386),
    (52946, 52946, 52949),
    (20678, 20678, 20681),
    (24125, 24125, 24128),
    (35973, 35973, 35976),
    (20329, 20329, 20332),
    (41310, 41310, 41313),
    (23039, 23039, 23042),
    (20091, 20091, 20094),
    (55097, 55097, 55100),
    (6420, 6420, 6424),
    (31837, 31837, 31840),
    (39118, 39118, 39120),
    (41906, 41906, 41908),
    (10090, 10090, 10093),
    (27885, 27885, 27888),
    (42508, 42508, 42511),
    (46506, 46506, 46508),
    (46509, 46509, 46511),
    (44253, 44253, 44255),
    (26094, 26094, 26097),
    (59263, 59263, 59265),
    (51888, 51888, 51890),
    (33439, 33439, 33441),
    (49647, 49647, 49649),
    (62661, 62661, 62663),
    (37751, 37751, 37753),
    (42907, 42907, 42909),
    (51972, 51972, 51974),
    (24171, 24171, 24173),
    (37303, 37303, 37305),
    (56943, 56943, 56944),
    (56050, 56050, 56051),
    (36155, 36155, 36156),
    (43070, 43070, 43071),
    (34478, 34478, 34479),
    (55110, 55110, 55111),
    (24451, 24451, 24452),
    (41612, 41612, 41613),
    (48689, 48689, 48690),
    (49653, 49653, 49654),
    (56965, 56965, 56966),
    (56947, 56947, 56948),
    (25091, 25091, 25092),
    (549, 549, 550),
    (30188, 30188, 30189),
    (16189, 16189, 16190),
    (59261, 59261, 59262),
    (26727, 26727, 26728),
    (18004, 18004, 18005),
    (8135, 8135, 8136),
    (20359, 20359, 20360),
    (15911, 15911, 15912),
    (10676, 10676, 10677),
    (31970, 31970, 31971),
    (9631, 9631, 9633),
    (24148, 24148, 24149),
    (27048, 27048, 27049),
    (43899, 43899, 43900),
    (9486, 9486, 9488),
    (30947, 30947, 30948),
    (10199, 10199, 10200),
    (28515, 28515, 28517),
    (3616, 3616, 3618),
    (18788, 18788, 18789),
    (26697, 26697, 26699),
    (22766, 22766, 22767),
    (47740, 47740, 47741),
    (22022, 22022, 22022),
    (119744, 19744, 19758),
    (21050, 21050, 21061),
    (33135, 33135, 33141),
    (24312, 24312, 24318),
    (18864, 18864, 18870),
    (24647, 24647, 24651),
    (29633, 29633, 29636),
    (26205, 26205, 26208),
    (37268, 37268, 37271),
    (22654, 22654, 22657),
    (51904, 51904, 51906),
    (31388, 31388, 31390),
    (22697, 22697, 22699),
    (51784, 51784, 51785),
    (16669, 16669, 16670),
    (21292, 21292, 21309),
    (131432, 31432, 31443),
    (28581, 28581, 28591),
    (23113, 23113, 23120),
    (40806, 40806, 40810),
    (24482, 24482, 24487),
    (18666, 18666, 18670),
    (33505, 33505, 33509),
    (21440, 21440, 21444),
    (51845, 51845, 51849),
    (10322, 10322, 10326),
    (29828, 29828, 29836),
    (131881, 31881, 31888),
    (32368, 32368, 32373),
    (52935, 52935, 52940),
    (28923, 28923, 28927),
    (19617, 19617, 19621),
    (16333, 16333, 16337),
    (43375, 43375, 43378),
]
decisions={int(k):v for k,v in {"1496":[[],"Andersen\u70ba\u57fa\u5730\u540d\uff0c\u95dc\u5cf6\u548c\u5341\u4e8c\u67b6\u6230\u6a5f\u4e00\u81f4"],"10683":[[18096,18096,18097],"\u53e5\u672b\u8ea1\u7121\u6cd5\u5c0d\u61c9\u7591\u554f\u8a9e\u6c23","\u4e94\u5341\u56db\u5104\u6cf3\u6c60\u4ecd\u5728\u898f\u5283"],"16333":[[48702,48702,48705],"\u53cd\u6389\u548c\u650f\u7f69\u4f7f\u5bb6\u5ead\u8b8a\u8abf\u53ca\u60c5\u7dd2\u63cf\u8ff0\u4e0d\u6e05","\u5169\u5e74\u524d\u8fd4\u53f0\u5357\u53ca\u7236\u50b3\u67f4\u71d2\u7d05\u8c46\u6e6f"],"17434":[[16714,16714,16721],"\u5305\u7262\u672a\u4fdd\u7559\u5305\u4e2d\u8207\u7cbd\u7684\u8ae7\u97f3","\u5357\u90e8\u65b0\u589e\u5341\u516b\u4f8b\u3001\u9f13\u5c71\u7fa4\u805a\u8207\u4e8c\u5341\u4e94\u65e5\u62c6\u9664\u5bbf\u820d"],"18666":[[33142,33142,33146],"\u6709\u6709\u758f\u5931\u91cd\u8907\uff0c\u5f71\u97ff\u8cac\u4efb\u5224\u8b80","\u9020\u6a4b\u570d\u7c6c\u7a7a\u9699\u8207\u7f8a\u95d6\u5165\u7684\u63a8\u6e2c"],"18864":[[20824,20824,20830],"\u91dd\u7a7a\u53ca\u5716\u6848\u9802\u4f7f\u9632\u507d\u7279\u5fb5\u53ca\u5217\u8209\u95dc\u4fc2\u4e0d\u660e","\u5916\u52de\u5e74\u9650\u53ef\u80fd\u7531\u4e5d\u5e74\u589e\u81f3\u5341\u4e8c\u5e74\u53ca\u85aa\u8cc7\u7591\u616e"],"20649":[[12341,12341,12346],"\u4ec1\u611b\u9109\u6703\u6b66\u754c\u7834\u58de\u884c\u653f\u5340\u8207\u5730\u540d\u95dc\u4fc2","\u7389\u5c71\u5c01\u5c71\u4e00\u500b\u591a\u6708\u53ca\u9112\u65cf\u7948\u798f"],"21050":[[25147,25147,25158],"\u7f3a\u7532\u8207\u64e0\u5f97\u5b57\u7fa9\u4e0d\u7b26\uff0c\u96d6\u53ef\u7531\u4eba\u6f6e\u63a8\u6e2c\u4ecd\u5254\u9664","\u5341\u4e09\u65e5\u4e8b\u4ef6\u3001\u5169\u6b21\u8a18\u904e\u3001\u8abf\u8077\u8207\u7504\u8a66"],"21292":[[118100,18100,18111],"\u96de\u51fa\u4f86\u7591\u70ba\u591a\u51fa\u4f86\u7684\u8aa4\u8f49\uff0c\u4e94\u767e\u81f3\u516d\u767e\u4e94\u5341\u8207\u8d85\u904e\u4e09\u6210\u4e5f\u4e0d\u4e00\u81f4","\u82f1\u570b\u56db\u5e74\u524a\u6e1b\u516b\u767e\u4e09\u5341\u5104\u82f1\u938a\u8207\u4e94\u5341\u842c\u8077\u7f3a"],"21440":[[29565,29565,29568],"\u9eb5\u78c5\u5e97\u53ca\u98df\u8882\u92b7\u4f7f\u884c\u696d\u8207\u6210\u672c\u8ca0\u64d4\u4e0d\u660e","\u64a4\u92b7\u7f70\u55ae\u5f8c\u4ecd\u611f\u51a4\u6789"],"23744":[[38978,38978,38981],"\u85dd\u540d\u8a31\u4e0d\u4e86\u88ab\u9010\u5b57\u8f49\u63db\u70ba\u8a31\u8882\u4e86","\u4e00\u5bb6\u56db\u53e3\u9760\u592a\u592a\u96f6\u5de5\u6536\u5165\u8207\u4e09\u9910\u4e0d\u7a69"],"25784":[[],"Ireland-\u7c4d\u6307\u611b\u723e\u862d\u7c4d\uff0c\u9a0e\u8eca\u5230\u6d3e\u51fa\u6240\u53ca\u6bd4\u624b\u52e2\u4e00\u81f4"],"28581":[[27869,27869,27877],"\u4e2d\u4f4e\u6536\u5165\u865f\u4f7f\u53d7\u8d08\u6236\u5225\u4e0d\u660e","\u798f\u5efa\u571f\u6a13\u8207\u82b1\u84ee\u98ef\u5e97\u8a08\u756b"],"29828":[[19131,19131,19137],"\u7121\u865f\u8207\u9019\u7b8d\u7b20\u4ed4\u4f7f\u672a\u53d7\u98a8\u96e8\u5f71\u97ff\u7684\u7bc4\u570d\u4e0d\u660e","\u6d0b\u83ef\u5de5\u6703\u8a34\u6c42\u8207\u5047\u7814\u7fd2\u771f\u6253\u5de5\u7591\u616e"],"32209":[[28783,28783,28787],"\u9ce5\u985e\u4fd7\u540d\u53ef\u80fd\u6210\u7acb\uff0c\u4f46\u7121\u6cd5\u7531\u53e5\u5167\u78ba\u8a8d\u5169\u7a2e\u9ce5\u7684\u7cbe\u78ba\u5c0d\u61c9","\u706b\u52e2\u672a\u6ce2\u53ca\u8eca\u8f1b\u53ca\u5e97\u5bb6\u6c11\u5b85\u5c40\u90e8\u53d7\u640d"],"32368":[[27847,27847,27853],"\u865f\u5b57\u53ca\u76f8\u4fb9\u4f7f\u652f\u6301\u52d5\u4f5c\u53ca\u5c0d\u8c61\u4e0d\u660e","\u738b\u9022\u83ef\u5fa9\u80b2\u4e8c\u5341\u591a\u5e74\u8207\u4e0a\u842c\u6735\u91ce\u767e\u5408"],"34977":[[],"\u5169\u8655\u30ac\u30b9\u5747\u6307\u74e6\u65af\uff0c\u91cd\u91cf\u662f\u5426\u8db3\u984d\u7684\u554f\u53e5\u5b8c\u6574"],"34998":[[],"\u30ac\u30b9\u70ba\u74e6\u65af\u501f\u8a5e\uff0c\u61c9\u91cd\u56db\u5341\u4e8c\u9ede\u4e94\u8207\u5be6\u91cd\u56db\u5341\u51fa\u982d\u5747\u4fdd\u7559"],"36364":[[59958,59958,59961],"\u53d7\u640d\u9e7f\u5197\u4f7f\u50b7\u52e2\u63cf\u8ff0\u4e0d\u660e","\u4e09\u7063\u8349\u8393\u82d7\u5148\u9577\u5927\u5f8c\u67af\u6b7b"],"43375":[[38974,38974,38977],"\u7b49\u4e00\u5de5\u7121\u6cd5\u78ba\u5b9a\u662f\u524d\u4e00\u5929\uff0c\u7334\u5c71\u4ea6\u7591\u8aa4\u8f49","\u912d\u59d3\u7537\u5b50\u5931\u696d\u3001\u5341\u591a\u5e74\u5438\u6bd2\u8207\u672a\u6212\u9664"],"44253":[[22772,22772,22774],"\u597d\u79ae\u4ed4\u672a\u80fd\u660e\u78ba\u8868\u9054\u6551\u96e3\u6642\u7684\u5c0f\u5fc3\u7ffc\u7ffc","\u8fd1\u671f\u7121\u76f4\u63a5\u5f71\u97ff\u4ecd\u9808\u7bc0\u6c34"],"52935":[[],"oo1-ba2-sang2\u70ba\u5e36\u8abf\u865f\u501f\u8a5e\uff0c\u4e09\u8655\u540c\u6307\u516b\u5341\u591a\u6b72\u60a3\u8005\uff0c\u4e8c\u6708\u53ca\u516b\u540d\u5be6\u7fd2\u8b77\u58eb\u8207\u5c0e\u5c3f\u793a\u7bc4\u4e00\u81f4"],"103532":[[2052,2052,2065],"\u6c99\u8fb2\u7591\u70ba\u6c99\u9f8d\u8aa4\u8f49\uff0c\u5f71\u97ff\u5834\u5730\u540d\u7a31","\u516b\u5e74\u516b\u5341\u4e09\u9ede\u4e00\u4e09\u5104\u5229\u606f\u8207\u8ce0\u511f\u8a34\u6c42"],"117545":[[],"\u5f37\u6ce2\u5668\u5169\u652f\u5929\u7dda\u3001\u8eca\u9580\u7121\u6cd5\u4e0a\u9396\u8207\u6797\u59d3\u5acc\u72af\u4e00\u81f4"],"124077":[[110685,10685,10700],"\u9ec3\u91d1\u624b\u63a5\u4ed4\u7c3f\u4f7f\u91d1\u878d\u5546\u54c1\u4e0d\u660e","\u7cbe\u9e7d\u6bcf\u516c\u65a4\u5341\u4e94\u5143\u3001\u5de5\u696d\u9e7d\u50f9\u683c\u6bd4\u4f8b\u8207\u98a8\u96aa"],"131881":[[23448,23448,23456],"\u7522\u5730\u4f4e\u672a\u6e96\u78ba\u4fdd\u7559\u7522\u5730\u50f9","\u6838\u96fb\u505c\u5de5\u96fb\u8cbb\u7591\u554f\u53ca\u74b0\u5718\u5e03\u689d"],"156055":[[],"K-\u5b83\u547d\u6307\u6d89\u76f8\u540c\uff0c\u975e\u8336\u8449\u3001\u7259\u818f\u85cf\u6bd2\u8207\u67e5\u7372\u5747\u4e00\u81f4"]}.items()}
before=read(DATA/'independent_v1/test.jsonl')
prior={r['id']:r for r in before}
original=ranges
ranges=[decisions.get(a,[[]])[0] or (a,b,c) for a,b,c in original]
records=[]
for rid,lo,hi in ranges:
 ids=list(range(lo,hi+1))
 assert not used.intersection(ids) and groups[lo]==groups[hi] and groups[lo] not in blocked
 x,y=(''.join(v[lo:hi+1]) for v in (z,t))
 records.append(dict(id=rid,original_pair_ids=ids,group_id=groups[lo],source_zh=x,target_nan=y,source_length=len(x)))
assert len(records)==len(set(r['id'] for r in records))==300
assert not set(r['id'] for r in old).intersection(r['id'] for r in records)
assert Counter(map(bucket,records))==Counter({i:n*3 for i,n in Counter(map(bucket,test)).items()})
fragments=[i for r in records for i in r['original_pair_ids']]
assert len(fragments)==len(set(fragments))
for r in records:
 assert not chunks(r)&taken
 taken.update(chunks(r))
for group in set(r['group_id'] for r in records):
 for v,side in [(z,0),(t,1)]:
  article=key(''.join(v[i] for i in articles[group]))
  assert not any(keys(r)[side] in article for r in test)
maximum={}
for side in (0,1):
 left=[keys(r)[side] for r in records]
 for label,others in [('history',old),('internal',records)]:
  right=[keys(r)[side] for r in others]
  matrix=process.cdist(left,right,scorer=fuzz.partial_ratio,workers=4)
  if label=='internal':np.fill_diagonal(matrix,0)
  maximum[label+('_zh' if side==0 else '_nan')]=float(matrix.max())
  assert matrix.max()<80
def stats(rows):
 lengths=[len(norm(r['source_zh'])) for r in rows]
 overlaps=[fuzz.ratio(*map(norm,xy(r))) for r in rows]
 return dict(n=len(rows),length_bins=[sum(bucket(r)==b for r in rows) for b in range(6)],
             mean_length=round(float(np.mean(lengths)),3),median=float(np.median(lengths)),
             mean_ratio=round(float(np.mean(overlaps)),3),ratio_ge90=sum(v>=90 for v in overlaps))
def kind(r):
 lo=r['original_pair_ids'][0]
 if r['id']>=100000:return 'adjacent'
 if not z[lo-1].endswith(end) and groups[lo]!=lo-1:return 'ending'
 return 'sentence'
print(stats(records),stats(test),maximum,Counter(map(kind,records)))
print(len(set(r['group_id'] for r in records)),len(fragments))

import io
from difflib import SequenceMatcher
topics=["\u649e\u64ca\u98a8\u96aa","\u8b66\u5b98\u919c\u805e","\u6d88\u9632\u6551\u56de","\u4e0d\u6015\u9ebb\u7169","\u74e6\u65af\u8db3\u91cf","\u8292\u679c\u9999","\u7b49\u5019\u5169\u5c0f\u6642\u4ee5\u4e0a","\u8ca8\u8eca\u4f4d\u7f6e","\u8ca7\u5bcc\u5dee\u8ddd","\u53cd\u554f\u7a0b\u5ea6","\u9084\u516c\u9053","\u8a55\u9152\u8272\u5473","\u7981\u6b62\u541e\u9152","\u8b66\u544a\u7aca\u8cca","\u8eca\u798d\u91cd\u50b7","\u4e0d\u6562\u4e82\u8dd1","\u751f\u6d3b\u7121\u8457","\u8ffd\u554f\u539f\u56e0","\u9996\u6b21\u7ffb\u76e4","\u50f9\u683c\u9ad8","\u8eca\u9580\u5e72\u64fe\u8207\u7aca\u6848","\u63d0\u6b3e\u6a5f\u8207\u6a39","\u7d00\u9732\u971e\u751f\u6daf","\u8036\u8a95\u76f8\u7247\u79ae\u7269","\u53e4\u8e5f\u5931\u706b","\u9084\u9858\u8aa4\u6703","\u7f70\u6b3e\u8207\u9935\u72d7","\u5047\u9214\u640d\u5931","\u5927\u96e8\u6436\u6536","\u5abd\u7956\u9032\u9999","\u806f\u7d50\u8eca\u4e8b\u6545","\u8ffd\u8d13\u8a8d\u9818","\u795e\u672c\u6559\u80b2","\u9078\u7968\u8207\u653f\u7b56","\u96de\u7fc5\u6539\u826f","\u6f8e\u6e56\u7968\u50f9","\u516d\u8f15\u50f9\u683c","\u5bd2\u6d41\u6b7b\u56e0","\u5674\u85e5\u6d88\u6bd2","\u7df4\u7fd2\u9a0e\u8eca","\u6a39\u6839\u8655\u7406","\u6f14\u54e1\u7247\u6578","\u6f01\u7372\u8207\u5783\u573e","\u9078\u8eca\u7701\u9322","\u9023\u7dda\u63a8\u85a6","\u7a4d\u6c34\u672a\u9000","\u91d1\u724c\u734e\u91d1","\u5931\u660e\u8fb2\u4fdd","\u674e\u5b89\u5403\u9eb5","\u96dc\u7ce7\u9eb5\u5305","\u55ae\u8eca\u8a9e\u8a00\u969c\u7919","\u5927\u809a\u6eaa\u6574\u6cbb","\u814e\u81df\u58de\u6b7b","\u6f01\u6751\u5df7\u9053","\u8c46\u85af\u7522\u671f","\u4fdd\u6bcd\u4f4f\u8655","\u5bbf\u820d\u52df\u6b3e","\u9c77\u9b5a\u8a98\u6355","\u5bb6\u65cf\u884c\u91ab","\u51b0\u93ae\u83dc\u982d","\u91d1\u7cbd\u6578\u91cf","\u5931\u800c\u5fa9\u5f97","\u9ce5\u985e\u6578\u91cf","\u8178\u7a7f\u5b54\u624b\u8853","\u8336\u5546\u8ce0\u511f","\u5348\u9910\u6709\u86c6","\u901f\u98df\u73a9\u5177","\u6377\u5f91\u610f\u5916","\u9280\u5e3d\u5de5\u85dd","\u86cb\u6bbc\u5783\u573e","\u9ed1\u718a\u6298\u8fd4","\u53cd\u9396\u5c11\u5e74","\u8a00\u8ad6\u53cd\u5f48","\u91d1\u68d7\u6599\u7406","\u7d19\u76d2\u6f32\u50f9","\u6377\u904b\u73bb\u7483","\u8490\u8b49\u52dd\u8a34","\u8b66\u65b9\u547c\u7c72","\u6b3e\u9805\u6b78\u9084","\u907a\u5931\u5f48\u85e5","\u5c0f\u9b5a\u5c3a\u5bf8","\u9e7d\u54c1\u5206\u8fa8","\u7532\u87f2\u5c55\u793a","\u653f\u7e3e\u9078\u6c11","\u82b1\u671f\u5ef6\u5f8c","\u5047\u65e5\u5212\u8239","\u6c5f\u8559\u6b4c\u8072","\u9130\u5c45\u770b\u6cd5","\u74e6\u65af\u91cd\u91cf","\u653f\u7b56\u63a8\u6e2c","\u7269\u50f9\u85aa\u8cc7","\u8c46\u85af\u5916\u89c0","\u5ba4\u53cb\u6559\u5506","\u8ecd\u8266\u907f\u98b1","\u81ea\u8cbb\u9805\u76ee","\u9084\u9858\u906d\u9047","\u571f\u5730\u6b63\u7fa9","\u6797\u91ab\u5e2b\u901d\u4e16","\u5b89\u5168\u7db2","\u8304\u82f3\u796d\u62dc","\u53f3\u624b\u53d7\u56f0","\u8525\u7530\u640d\u5931","\u5df7\u5bec\u547d\u540d","\u7d05\u8c46\u6e6f\u958b\u5e97","\u9632\u6b62\u8650\u5f85","\u6d41\u6d6a\u7537\u5b69","\u6301\u7e8c\u9935\u98df","\u8abf\u58d3\u6c34\u69fd","\u7236\u6bcd\u5f8c\u6094","\u9eb5\u5e97\u8ddd\u96e2","\u590f\u65e5\u9910\u9ede","\u737c\u7334\u8993\u98df","\u63d0\u6b3e\u6a5f\u9580\u795e","\u5ba2\u8eca\u884c\u7a0b","\u6230\u6a5f\u90e8\u7f72","\u76f4\u5347\u6a5f\u964d\u843d","\u8fb2\u5730\u4e3b\u4eba","\u5bbf\u820d\u5fc3\u9858","\u904a\u5ba2\u5403\u86cb","\u5e3d\u5b50\u50f9\u683c","\u53e4\u8e5f\u5f62\u6210","\u8eca\u4e0a\u5b09\u9b27","\u5348\u9910\u87f2\u5bb3","\u4e09\u661f\u8525\u98a8\u707d","\u63d0\u544a\u6c42\u511f","\u641c\u5c0b\u9ed1\u718a","\u8eca\u6d41\u6551\u8b77","\u9632\u7aca\u904e\u5e74","\u6f8e\u6e56\u5047\u9214","\u9109\u6c11\u6b0a\u76ca","\u76f8\u7247\u79ae\u7269","\u5efa\u570b\u5e02\u5834","\u62d6\u540a\u63aa\u65bd","\u9a0e\u8eca\u7bc0\u80fd","\u9eb5\u5e97\u7279\u8272","\u8cfc\u8eca\u7701\u9322","\u8292\u679c\u7522\u5b63","\u6236\u7c4d\u4eba\u6578","\u7537\u7ae5\u624b\u8853","\u65b0\u66f8\u7c3d\u540d","\u71d2\u8089\u7cbd\u6f14\u5531","\u8fb2\u4fdd\u8996\u969c","\u7b49\u5019\u73ed\u8eca","\u53e3\u7891\u6210\u672c","\u862d\u82b1\u5c55","\u9152\u5f8c\u99d5\u8239","\u5317\u4e0a\u6297\u722d","\u8abf\u6f32\u91d1\u984d","\u5c0f\u9ed1\u868a\u9632\u6cbb","\u904a\u5ba2\u53d7\u9a5a","\u6cd5\u5b98\u614b\u5ea6","\u5927\u806f\u76df\u7d00\u9304","\u5165\u7344\u670d\u5211","\u6c7a\u5b9a\u4fdd\u7559","\u6578\u91cf\u5c11","\u8b66\u7d00\u5f0a\u6848","\u9ec3\u91d1\u8ab2\u7a05","\u6587\u5b78\u9928\u6f14\u594f","\u8ecd\u516c\u6559\u52a0\u85aa","\u5973\u7ae5\u843d\u6c34","\u57fa\u672c\u5de5\u8cc7","\u505c\u96fb\u6436\u4fee","\u8591\u9905\u5c4b","\u6d77\u5de1\u796d\u62dc","\u7f8e\u8853\u9928\u898f\u5283","\u6524\u4f4d\u589e\u8a2d","\u9435\u7c60\u718a","\u90f5\u5dee\u9632\u72ac","\u5e03\u888b\u6232\u4eba\u7269","\u7d05\u8336\u706b\u934b","\u8336\u7f50\u8d70\u79c1","\u76e3\u8b77\u6b0a\u722d\u8b70","\u6d3e\u9063\u88c1\u54e1","\u6f01\u4fdd\u689d\u4ef6","\u90e8\u843d\u7269\u8cc7","\u5b78\u9a0e\u8eca","\u79fb\u8eca\u7f70\u55ae","\u82b1\u74f6\u7d22\u8cfc","\u5bb6\u4eba\u5831\u8b66","\u6728\u5076\u64cd\u4f5c","\u6f14\u5531\u6703\u6642\u9593","\u8f4e\u8eca\u5e73\u4ea4\u9053","\u6d74\u5ba4\u5831\u8b66","\u5730\u57fa\u584c\u9677","\u649e\u7834\u8eca\u7a97","\u7269\u50f9\u6f32\u5e45","\u8f3b\u5c04\u7a4d\u6c34","\u5730\u4e0b\u7a7a\u9593","\u9650\u6c34\u6642\u9593","\u9152\u5f8c\u99d5\u99db","\u964d\u96e8\u964d\u6eab","\u5c3f\u5d29\u75c7","\u4e2d\u9593\u4eba","\u5f71\u7247\u958b\u7f70","\u64bf\u8c61\u68cb","\u7167\u7247\u53f2\u6599","\u4fbf\u7576\u59d3\u540d","\u737c\u7334\u6436\u98df","\u6bcd\u5b50\u56de\u61b6","\u6d77\u9bae\u6f32\u50f9","\u6297\u8b70\u8a34\u6c42","\u589c\u8c37\u6551\u63f4","\u5077\u9999\u7210","\u6797\u908a\u7a4d\u6c34","\u6c61\u6c34\u6297\u722d","\u706b\u5834\u570d\u89c0","\u5973\u7ae5\u906d\u5e36\u8d70","\u8292\u679c\u51fa\u53e3","\u7cd6\u5ee0\u5c55\u6f14","\u5973\u5b69\u5831\u8b66","\u82b1\u751f\u9078\u5225","\u706b\u5c71\u7d44\u6210","\u571f\u6a13\u89c0\u5149","\u8292\u679c\u51b0\u54c1","\u52a0\u6c34\u7ad9","\u9ad8\u96c4\u8cb7\u6c34","\u8eca\u5167\u641c\u6551","\u649e\u7246\u8072\u97ff","\u884c\u674e\u8259\u8f09\u4eba","\u8fb2\u5730\u501f\u7528","\u795e\u7d93\u624b\u8853","\u9435\u8ecc\u8ca8\u8eca","\u8b77\u8549\u63aa\u65bd","\u5abd\u7956\u51fa\u5de1","\u6797\u66f8\u8c6a\u8fd4\u9109","\u767e\u8ca8\u7bc0\u6c34","\u80b2\u5b30\u74b0\u5883","\u6771\u4eac\u5efa\u8a2d\u8cbb","\u7368\u6728\u821f\u91cd\u91cf","\u6d77\u95dc\u6514\u67e5","\u82b1\u8fb2\u63a1\u6536","\u70f9\u98ea\u8ab2\u7a0b","\u795e\u660e\u642c\u9077","\u76f4\u6392\u8f2a","\u7269\u50f9\u9810\u671f","\u83dc\u50f9\u6210\u672c","\u5510\u6587\u6b63\u8fd4\u5bb6","\u585e\u8eca\u8fa8\u8b58","\u6bcd\u6821\u6f14\u8b1b","\u7834\u6d6a\u8996\u91ce","\u5b78\u7ae5\u5065\u5eb7","\u6295\u8cc7\u640d\u5931","\u516c\u5fb7\u5fc3","\u8c46\u82b1\u5e74\u8cc7","\u8170\u90e8\u8737\u66f2","\u74b0\u5cf6\u52df\u6b3e","\u90f5\u5c40\u71df\u6536","\u54c1\u724c\u98a8\u5473","\u7267\u5e2b\u611b\u53f0","\u8fb2\u6c11\u96c6\u7d50","\u79fb\u6a39\u5b58\u6d3b\u7387","\u6f01\u7372\u56f0\u5883","\u7591\u4f3c\u907a\u68c4","\u8a0e\u50b5\u79fb\u9001","\u52a0\u5f37\u5de1\u908f","\u727d\u8eca\u756b\u9762","\u4ea4\u8ca8\u5ef6\u9072","\u767d\u9dfa\u9de5","\u6232\u8ff7\u640d\u5931","\u84c4\u6c34\u6c60\u6df1\u5ea6","\u50b3\u6388\u7d55\u5b78","\u4f7f\u7528\u524d\u63d0\u9192","\u9738\u51cc\u6094\u610f","\u6e1b\u58d3\u4f9b\u6c34","\u9935\u72d7\u7f70\u6b3e","\u81ea\u88fd\u91ac\u6599","\u6cf3\u6c60\u6f0f\u6c34","\u58be\u4e01\u8eca\u6f6e","\u9ad8\u9435\u649e\u7f8a","\u932b\u5b89\u5c71\u6559\u80b2","\u507d\u9020\u8b49\u4ef6","\u7f70\u5beb\u9ad4\u7f70","\u6d77\u4e0a\u6551\u63f4","\u6350\u6821\u722d\u8b70","\u51cd\u7d50\u9810\u7b97","\u5169\u5cb8\u4ea4\u6d41","\u734e\u5b78\u91d1\u8fb2\u5730","\u6c23\u7206\u8abf\u67e5","\u5b78\u751f\u4e8b\u6545","\u5927\u6a13\u5c64\u6578","\u5f48\u85e5\u5eab","\u6d77\u9c7a\u6f32\u5e45","\u7ad9\u724c\u5931\u7aca","\u666e\u6e21\u6350\u8d08","\u5bb6\u66b4\u5b89\u7f6e","\u96de\u7fc5\u586b\u9921","\u541e\u9999\u8868\u6f14","\u5854\u53f0\u758f\u5931","\u8336\u8449\u86cb\u5783\u573e","\u7802\u7cd6\u6210\u672c","\u8fa8\u8b58\u5047\u9214","\u570b\u969b\u7af6\u8cfd","\u6587\u65e6\u98a8\u96e8","\u692a\u67d1\u50f9\u91cf","\u6392\u968a\u652f\u6301","\u8b77\u7406\u793a\u7bc4","DNA\u78ba\u8a8d","\u5b78\u751f\u50f9\u503c\u89c0","\u524d\u592b\u8207\u5bb6\u66b4","\u737c\u7334\u904e\u8857"]
assert len(topics)==len(records)
topics=[decisions[a][2] if a in decisions and decisions[a][0] else topic for (a,b,c),topic in zip(original,topics)]
lookup={r['id']:topic for r,topic in zip(records,topics)}

random.Random(20261219).shuffle(records)
def lines(rows):
 return ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
files={'test.jsonl':lines(records),
       'test_inputs.jsonl':lines(dict(id=r['id'],source_zh=r['source_zh']) for r in records),
       'test_references.jsonl':lines(dict(id=r['id'],target_nan=r['target_nan']) for r in records)}
audit=io.StringIO()
w=csv.writer(audit)
w.writerow('old_id new_id decision reason old_zh old_nan new_zh new_nan old_len new_len old_ratio new_ratio focus'.split())
notes={}
occupied={i for a in before for i in a['original_pair_ids']}
assert set(decisions)=={int(r['id']) for r in csv.DictReader((DATA/'independent_v1/review.csv').open(encoding='utf-8-sig')) if r['reviewer_check']}
assert max(Counter(r['group_id'] for r in records).values())<=3
for a,b in zip(before,records):
 i=a['id']
 if i not in decisions:
  assert a==b
  continue
 change,reason=decisions[i][:2]
 assert bucket(a)==bucket(b)
 if change:
  assert b['id']==change[0] and not occupied.intersection(b['original_pair_ids'])
  assert fuzz.ratio(*xy(b))<90
 else:assert a==b
 notes[b['id']]=lookup[b['id']] if change else reason
 w.writerow([i,b['id'],'replace' if change else 'keep',reason,*xy(a),*xy(b),len(xy(a)[0]),len(xy(b)[0]),round(fuzz.ratio(*xy(a)),2),round(fuzz.ratio(*xy(b)),2),lookup[b['id']]])
files['replacements.csv']=audit.getvalue().encode('utf-8-sig')
stream=io.StringIO()
writer=csv.writer(stream)
writer.writerow('id group_id first_line last_line unit length source_zh target_nan semantic_focus changed_spans similarity_pct review strict_review_note'.split())
for r in records:
 x,y=xy(r)
 edits=' | '.join(x[a:b]+' -> '+y[c:d] for op,a,b,c,d in SequenceMatcher(None,x,y,autojunk=False).get_opcodes() if op!='equal')
 ids=r['original_pair_ids']
 writer.writerow([r['id'],r['group_id'],ids[0],ids[-1],kind(r),len(x),x,y,lookup[r['id']],edits,round(fuzz.ratio(x,y),2),'LLM core meaning accepted',notes.get(r['id'],'')])
files['review.csv']=stream.getvalue().encode('utf-8-sig')
manifest=dict(version='independent_v2',previous=stats(before),reviewed=len(notes),replaced=sum(bool(v[0]) for v in decisions.values()),seed=20261219,source='icorpus original Mandarin + manually revised automatic Han characters, one-based inclusive line numbers. NFC, whitespace removed.',
 split=stats(records),original_test=stats(test),bins_upper_inclusive=limits,
 unit_counts=Counter(map(kind,records)),groups=len(set(r['group_id'] for r in records)),max_per_group=max(Counter(r['group_id'] for r in records).values()),raw_lines=len(fragments),
 exclusion='Old test, splits/reconstructed/reconstructed_v3 dev and pool, historical review IDs. Block used byline groups and any group containing a shared 10-gram. Test numeric IDs are not raw line numbers.',
 checks='No repeated raw IDs or example IDs, no shared 10-grams inside set or with history across either language. Same-side partial_ratio <80. NFC, strip whitespace/punctuation and map tai to traditional.',
 max_partial_ratio=maximum,review='LLM aligned edit review with selective context inspection, no human certification. 27 flagged pairs and substitutes reviewed for meaning. Unflagged reviews inherited from v1. Mixed scripts retained when unambiguous.',
 selection='Target old test length counts x3. Same-bin alternative pairs to reduce extreme overlap; shared character ratio is RapidFuzz ratio. No model output selection. Rebuild uses frozen line ranges and reviewer decisions.',
 limitations='Byline groups approximate articles. Endings may be context dependent. Some adjacent sentences. Shared glyph bias and original transcript errors remain. Cluster by group_id for inference. Cannot rule out pretraining exposure.',
 sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
files['manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
outdir=Path(__file__).resolve().parent
for name,data in files.items():
 dest=outdir/name
 if dest.exists() and dest.read_bytes()!=data:raise ValueError('Existing file differs: '+name)
for name,data in files.items():
 dest=outdir/name
 if not dest.exists():
  with dest.open('xb') as f:f.write(data)
 assert dest.read_bytes()==data
assert len(read(outdir/'test_inputs.jsonl'))==300
assert all(set(r)=={'id','source_zh'} for r in read(outdir/'test_inputs.jsonl'))
print('Verified all files')
