"""Rebuild the reviewed V3 splits. Run with -B; --write requires a new output directory."""
from pathlib import Path
import json,csv,hashlib,random,unicodedata as ud,statistics as st,sys
from difflib import SequenceMatcher
from collections import Counter
from bisect import bisect_left
from rapidfuzz import fuzz,process
D=Path(__file__).resolve().parents[1]/'data'
V=D/'reconstructed'
O=D/'reconstructed_v3'
def read(p):return [json.loads(l) for l in p.read_text(encoding='utf8').splitlines()]
assert hashlib.sha256((V/'review.csv').read_bytes()).hexdigest()=='1330e22959435802572675f780f418839614eaf14a4737652e0dd12d23e6c95c'
assert hashlib.sha256((V/'candidates.jsonl').read_bytes()).hexdigest()=='aedbaa6d7f53dae27b85716743b507af2b89b2081cb765c8fb2b7d60537aecba'
old=list(csv.DictReader((V/'review.csv').open(encoding='utf-8-sig')))
C={r['id']:r for r in read(V/'candidates.jsonl')}
orig=[int(r['id']) for r in old]
def xy(r):return r['source_zh'],r['target_nan']
def diff(r):
    x,y=xy(r)
    return [(x[a:b],y[c:d]) for op,a,b,c,d in SequenceMatcher(None,x,y,autojunk=False).get_opcodes() if op!='equal']

import re
reject={orig[int(n)]:why for n,why in re.findall(r'(\d+)([^\d\s]+)',"""794前年變等年 161前年變等年 231月曆字形可疑 6他在誤為醫治 7得主誤為直煮 16夾心餅詞義不清 18各寺廟經費誤植 20藉著巧妙誤植 21淪為誤為輪做 22無法可管誤植 23巨大誤作大摸
25季節誤作節貴 33超載誤作搜在 39也誤作抑 42不多變無罪 55因為子句未完 58棚子誤作平仔 65小黃瓜詞形存疑 70定期誤植 73開城地名誤植 75瓦斯表記不一致 77量詞及塗鴉譯法可疑
87改編浩大誤植 89船名對調 93想要變想袂 97鄭重誤植 99免不了譯法疑義 100育種誤植 101鯛魚誤植 102柏油譯文可疑 103他在誤植 104粿子變雞仔 105鏈球菌誤植 106眼睛誤植
108俗稱誤植 109身體不適變歹命 110徵兆誤植 111筏子溪地名錯 112姓名誤植 113常常誤植 114氧氣誤植 115接駁誤植 118斑駁譯法疑義 119冒品缺失 120掉髮誤植
121課稅譯法可疑 122水池誤植 123備誤作深 124不具誤植 125洪水語義存疑 134灑誤為也 135水字遺漏 136標誤為憑 137增媒體 140汗誤植 142四千數字錯 143直徑漏字
147呼籲誤植 150紋理譯法存疑 151專名存疑 152零誤植 154心悸誤植 156煙霧誤作分 158編輯誤植 159多誤植 160道誤植 162落實譯法存疑 163漠視誤植 165烘焙缺字
166莊姓誤植 167政誤植 169太誤植 174誠誤植 175院誤植 178貨誤植 180鳥名存疑 181恐怖誤植 184貧困誤植 187量詞誤植 190靜坐誤植 196鄙視誤植 199林誤植
201南瀛誤植 203爬誤植 205近千誤植 206拇指誤植 210匯款誤植 212理由變旅遊 213水庫誤植 215竹筏誤植 216還變要 219姓氏誤植 221瓦斯表記 226刀誤植 229而誤植
234陳哲男誤植 238地變袋 240醫院省略 241定期誤植 244照護誤植 247年齡錯 249予誤作號 267間歇缺漏 270小黃誤植 281吐瀉缺漏 282另外省略 284讓誤作禍
285年齡省略 291習變生 292去變起 296初步變粗暴 301道變都 303空照誤植 305熟悉誤植 309鼓勵缺漏 311潛艇誤植 315體操誤植 319種在變政治 321烏魚子缺字
326習俗誤植 328拚變面 330農村缺字 331交錯變含 332組織名錯 344大樹誤植 345盜採誤植 346不高變無權 347姓氏誤植 348猝死誤植 350北上誤植 351檢察官誤植
354煮熟變紫色 363月份錯 366出席誤植 371糕栫譯法不明 373林字增入 374推擠誤植 383廟會誤植 384及變青盲 393低收入戶誤植 409量詞誤植 411淤積誤植 414庫缺字
420編號誤植 427差誤植 428櫃盤誤植 431突擊誤植 436三十誤植 439噸誤植 444編寫誤植 454丟菸蒂誤植 465地名誤植 468得主誤植 483倍增誤植 489方位誤植
492煮熟變紫色 497另字誤植 502鰻魚誤植 505坐誤作濟 509獨輪車誤植 510戒護誤植 515車道誤植 526接駁誤植 527姓氏錯 531配置誤植 532商圈誤植 537寄居蟹存疑
548貿易漏字 551允諾誤植 552比例誤植 554浪板誤植 556種植缺字 564地名存疑 565接駁誤植 572六年級變落年級 573跨步誤植 582移植缺字 591姓氏錯 593長度缺字
608清脆誤植 609陳列館誤植 612習俗誤植 616前途誤植 617上誤作目 619爬誤植 621恐嚇誤植 624上誤作目 625甜度存疑 628假裝譯法存疑 630年初誤植 631償還誤植
646救助誤植 647遷廠誤植 654姓氏錯 655奄誤植 658脈絡誤植 661是誤作四 662位子誤植 678草編誤植 680五誤植 681瓦斯表記 682靜坐誤植 702想要變想袂 707給變好
714年齡誤植 715爬誤植 716樹脂誤植 718袋變地 725仙人掌誤植 729碗誤植 730增幾 743竟然誤植 750找變坐 751擠變鎮 755搭變借 758瓦斯表記 763還變由
764人瑞誤植 768掩人耳目缺字 779量詞誤植 782信徒誤植 787帝國誤植 791法院誤植 796免費缺字 797噸誤植 799瑞豐地名錯 800階梯式誤植 802收割誤植 809端誤植
810龍捲誤植 813傳喚誤植 818黑膠誤植 820外貌誤植 823數量誤植 828認知變任豬 834長度缺字 836多名變坐名 840搭誤植 845速度缺字 847十名誤植 859掉以輕心譯法存疑
861都變農 870解剖誤植 872應景誤植 886搜索誤植 890屢勸誤植 901氧氣誤植 913認同誤植 914裙子遺漏 916幸運誤植 919少校誤植 922頻頻誤植 933量詞誤植
940玩變損 943鎂誤植 949嗆聲誤植 950領取省略 955乳製誤植 956炸蝦誤植 961足球誤植 963樟芝誤植 968仙人掌存疑 971傾向誤植 978呈現變重現 984技術譯法錯
985台日誤植 986領取變中 1000投訴誤植 1003牟利誤植 1013呈現變重現 1017低薪誤植 1019也誤作抑 1028虎頭蜂誤植 1029種植省略 1030玩味譯法存疑 1032攙扶誤植
1044量詞誤植 1056躁鬱症誤植 1057斤誤植 1066沼氣誤植 1069之友會誤植 1076住誤植 1094坪誤植""")}
def bucket(r):return bisect_left([20,40,60,80,100],r['source_length'])
def counts(ids):return [sum(bucket(C[i])==j for i in ids) for j in range(6)]
def sim(r):return fuzz.ratio(*xy(r))

def key(x):return ''.join(c for c in ud.normalize('NFC',x) if not c.isspace() and not ud.category(c).startswith('P')).replace('台','臺')
def keys(r):return tuple(map(key,xy(r)))
def grams(x):return {x[j:j+10] for j in range(len(x)-9)}
def chunks(r):return set.union(*(grams(x) for x in keys(r)))
test=read(D/'splits/test.jsonl')
def conflict(r,refs):
    return any(process.extractOne(k,other,scorer=fuzz.partial_ratio,score_cutoff=80) for k,other in zip(keys(r),refs))
def raw(name):return ['']+[''.join(x.split()) for x in next((D/'raw').rglob(name+'.txt')).read_text(encoding='utf8').splitlines()]
zh,nan=raw('原始華語'),raw('自動標人工改漢字')
def fragments(r):
    return [(key(zh[i]),key(nan[i])) for i in r['original_pair_ids']]
def fragmatch(r,refs):
    return any(process.extractOne(k,other,scorer=fuzz.partial_ratio,score_cutoff=80) for pair in fragments(r) for k,other in zip(pair,refs) if len(k)>=6)
def refs(ids):return tuple(zip(*(keys(C[i]) for i in ids)))
testrefs=tuple(zip(*map(keys,test)))
blocked=set().union(*map(chunks,test))
for i,r in list(C.items()):
    j=r['original_pair_ids'][-1]+1
    if i in orig or j not in C or j in orig or r['group_id']!=C[j]['group_id']:continue
    s=C[j]
    if not 101<=r['source_length']+s['source_length']<=186:continue
    q=dict(r,id=100000+i,original_pair_ids=r['original_pair_ids']+s['original_pair_ids'],
                                source_zh=r['source_zh']+s['source_zh'],target_nan=r['target_nan']+s['target_nan'],
                                source_length=r['source_length']+s['source_length'])
    C[q['id']]=q
for i,r in list(C.items()):
    if i in orig or i>100000:continue
    q=r.copy()
    for n in range(2,6):
        j=q['original_pair_ids'][-1]+1
        if j not in C or j in orig or r['group_id']!=C[j]['group_id']:break
        s=C[j]
        q=dict(q,id=(n-1)*100000+i,original_pair_ids=q['original_pair_ids']+s['original_pair_ids'],
                                source_zh=q['source_zh']+s['source_zh'],target_nan=q['target_nan']+s['target_nan'],
                                source_length=q['source_length']+s['source_length'])
        if q['source_length']>186:break
        if n>=3 and 61<=q['source_length']:C[q['id']]=q
trusted=Counter(e for i in orig if i not in reject for e in diff(C[i]))
def unknown(r):return [(a,b) for a,b in diff(r) if not trusted[a,b]]
def rank(i):
    r=C[i]
    return sum(1+max(len(a),len(b))*.3 for a,b in unknown(r))*3+abs(sim(r)-66)*1.2+random.Random(i).random()*2

assert len(orig)==len(set(orig))==1100 and all(xy(r)==xy(C[i]) for i,r in zip(orig,old))
splits={i:int(n>=100) for n,i in enumerate(orig)}
def indices(ids):return tuple(zip(*(keys(C[i]) for i in ids)))
balance={i for i in orig if i not in reject and sim(C[i])>=90 and bucket(C[i]) in range(1,5)}
base=[i for i in orig if i not in reject and i not in balance]
def sr(i):return C[i]['group_id']
def occupied(seq):return set().union(blocked,*(chunks(C[i]) for i in seq))
def parts(seq):return [i for r in seq for i in C[r]['original_pair_ids']]

excluded={int(n):why for n,why in re.findall(r'(\d+)([^\d\s]+)',"""9570數字及語序疑義 42074伸變賰 42341耗誤植 46457剝誤植 55038煙草誤植 55349錄誤植 38292調誤植 44166蜂蛹誤植 48859多誤植 42020爬誤植
1576詞義或字形存疑 3327詞義或字形存疑 3552詞義或字形存疑 4047詞義或字形存疑 4514詞義或字形存疑 5094詞義或字形存疑 5464詞義或字形存疑 6425詞義或字形存疑
8383詞義或字形存疑 8545詞義或字形存疑 14379詞義或字形存疑 15349詞義或字形存疑 15651詞義或字形存疑 15864詞義或字形存疑 17425詞義或字形存疑
18125詞義或字形存疑 18371詞義或字形存疑 19197詞義或字形存疑 19751詞義或字形存疑 20032詞義或字形存疑 20930詞義或字形存疑 21405詞義或字形存疑
21694詞義或字形存疑 22530詞義或字形存疑 24643詞義或字形存疑 25180詞義或字形存疑 25400詞義或字形存疑 25635詞義或字形存疑 27079詞義或字形存疑
27889詞義或字形存疑 30085詞義或字形存疑 30158詞義或字形存疑 30392詞義或字形存疑 31758詞義或字形存疑 32368詞義或字形存疑 35458詞義或字形存疑
36397詞義或字形存疑 37276詞義或字形存疑 38508詞義或字形存疑 39534詞義或字形存疑 39574詞義或字形存疑 40071詞義或字形存疑 40101詞義或字形存疑
40188詞義或字形存疑 40271詞義或字形存疑 40375詞義或字形存疑 41052詞義或字形存疑 41192詞義或字形存疑 41314詞義或字形存疑 42486詞義或字形存疑
43676詞義或字形存疑 46544詞義或字形存疑 46933詞義或字形存疑 48525詞義或字形存疑 48603詞義或字形存疑 51988詞義或字形存疑 52271詞義或字形存疑
52684詞義或字形存疑 53176詞義或字形存疑 53353詞義或字形存疑 55087詞義或字形存疑 57112詞義或字形存疑 59965詞義或字形存疑 63139詞義或字形存疑
101425詞義或字形存疑 104753詞義或字形存疑 104994詞義或字形存疑 105377詞義或字形存疑 115730詞義或字形存疑 121146詞義或字形存疑 130867詞義或字形存疑
132491詞義或字形存疑 132519詞義或字形存疑 133208詞義或字形存疑 133314詞義或字形存疑 134344詞義或字形存疑 134578詞義或字形存疑 135622詞義或字形存疑
136893詞義或字形存疑 137188詞義或字形存疑 139079詞義或字形存疑 139464詞義或字形存疑 140014詞義或字形存疑 140220詞義或字形存疑 140391詞義或字形存疑
140657詞義或字形存疑 140894詞義或字形存疑 141022詞義或字形存疑 141814詞義或字形存疑 143045詞義或字形存疑 143220詞義或字形存疑 143938詞義或字形存疑
148706詞義或字形存疑 150177詞義或字形存疑 150226詞義或字形存疑 150716詞義或字形存疑 151063詞義或字形存疑 155577詞義或字形存疑 4997詞義或字形存疑
5382詞義或字形存疑 15734詞義或字形存疑 21150詞義或字形存疑 24310詞義或字形存疑 32494詞義或字形存疑 37188詞義或字形存疑 38467詞義或字形存疑
39464詞義或字形存疑 40011詞義或字形存疑 40293詞義或字形存疑 40603詞義或字形存疑 40660詞義或字形存疑 41814詞義或字形存疑 42827詞義或字形存疑
42859詞義或字形存疑 43045詞義或字形存疑 43086詞義或字形存疑 48706詞義或字形存疑 50186詞義或字形存疑 50461詞義或字形存疑 52145詞義或字形存疑
52169詞義或字形存疑 52692詞義或字形存疑 53189詞義或字形存疑 55115詞義或字形存疑 136896詞義或字形存疑 233878詞義或字形存疑 237514詞義或字形存疑
237914詞義或字形存疑 239371詞義或字形存疑 245403詞義或字形存疑 246794詞義或字形存疑 251238詞義或字形存疑 252371詞義或字形存疑 254461詞義或字形存疑
255125詞義或字形存疑 256286詞義或字形存疑 259122詞義或字形存疑 259303詞義或字形存疑 259733詞義或字形存疑 361320詞義或字形存疑 1428詞義或字形存疑
8539詞義或字形存疑 32491詞義或字形存疑 33211詞義或字形存疑 45647詞義或字形存疑 51786詞義或字形存疑 136909詞義或字形存疑 237733詞義或字形存疑
237916詞義或字形存疑 240014詞義或字形存疑 245399詞義或字形存疑 254459詞義或字形存疑 261320詞義或字形存疑 351218詞義或字形存疑 36896詞義或字形存疑
45563詞義或字形存疑 49895詞義或字形存疑 105371詞義或字形存疑 236145詞義或字形存疑 243923詞義或字形存疑 249596詞義或字形存疑 337916詞義或字形存疑
8526詞義或字形存疑 36911詞義或字形存疑 23401詞義或字形存疑 33868詞義或字形存疑 38921詞義或字形存疑 53071詞義或字形存疑 56016詞義或字形存疑
247444詞義或字形存疑 360566詞義或字形存疑 """)}
badparts=set()
for i in excluded:
    if i<100000:badparts.update(C[i]['original_pair_ids'])
reviewed=set(map(int,"""347081 260584 249520 1162 1242 3048 3581 3700 4053 4342 4352 4529 4753 5014 5371 8031 8885 12940
16388 17019 17221 18701 18840 19116 19589 20180 21367 21512 21756 21832 22211 22349 22527 23401
23803 23826 23850 23941 23964 24196 24476 24820 25214 25318 25857 26034 26519 26866 26959 27393
27677 27715 27929 28302 29320 29469 29930 30260 30621 31094 31731 32037 32124 32270 32314 32355
32420 32635 32763 32794 32949 33116 33208 33265 33314 33456 33571 33604 33734 33868 33999 34091
34183 34299 34353 34461 34578 34699 34810 34827 34970 35094 35223 35342 35505 35622 35868 36077
36105 36145 36229 36293 36344 36418 36516 36538 36798 36970 36998 37095 37193 37303 37339 37441
37518 37590 37739 37829 37866 37916 38049 38191 38263 38453 38529 38577 38624 38714 38758 38921
39059 39092 39312 39373 39462 39922 40022 40135 40162 40220 40380 40400 40458 40657 40670 40722
40740 41022 41427 41644 41735 42076 42297 42338 42385 42474 42681 42811 42841 42916 42972 43017
43066 43132 43211 43253 43319 43461 43513 43762 43792 43820 43942 43954 44011 44037 44122 44185
44342 44453 44512 44664 44891 45160 45247 45262 45419 45487 45596 45631 45662 45781 45821 45999
46161 46317 46403 46480 46528 46608 46721 46808 46916 46924 47140 47166 47220 47278 47309 47456
47520 47638 47785 47802 47898 47942 48093 48117 48202 48312 48496 48516 48533 48737 48752 48807
49081 49284 49302 49328 49411 49439 49520 49577 49600 49687 49825 50099 50210 50305 50338 50470
50602 50716 50835 50872 50938 50952 51063 51091 51211 51257 51330 51507 51691 51759 51881 51917
51948 52080 52182 52206 52376 52470 52633 52998 53071 53093 53174 53242 53259 53463 53514 53578
53598 53658 53688 54040 54072 54104 54126 54155 54231 54487 54530 54633 54806 54910 55005 55062
55125 55152 55202 55250 55256 55317 55340 55362 55428 55498 55545 55611 55621 55651 55702 55753
55787 55997 56016 56071 56100 56150 56281 56544 56704 56756 56810 56875 56919 57012 57126 57141
57197 57311 57402 57432 57526 57618 57672 57713 57875 57912 57962 58051 58136 58368 58428 58498
58683 58810 58877 59314 59365 59657 59676 59733 59788 59861 59916 59944 60024 60179 60232 60241
60333 60365 60409 60432 61155 61378 61405 61727 61769 61879 61916 62017 62128 62329 62412 62461
62520 62535 62741 62881 62985 63023 63049 63275 63347 63413 63605 64102 103728 104262 125139 132676
133932 151638 153277 153748 153994 202898 234077 234612 234726 235462 236813 237688 238356 238382
238479 239519 239601 239957 240925 242550 243175 243738 243866 244552 245314 246244 246303 246775
246856 247084 247444 248590 249230 249384 251589 251656 252060 252832 253393 254456 254972 255023
255582 255729 255804 255942 256222 257062 257270 257345 257646 257770 258116 258297 258888 258952
258978 259125 259180 259444 260124 260372 260614 260632 261102 261525 261575 261660 262175 262386
262893 262947 263143 263960 264070 337208 353491 360566 360970 361307 361812 362435 362802 362851
363830 457815 17292 19572 21126 27469 27788 29088 29466 29620 30299 30930 32318 32676 33069 33499
33732 34842 35876 36519 37124 37157 37478 37798 38061 38389 39174 39396 39728 39988 40343 41187
41514 41624 42286 42327 42561 43649 44026 44540 44781 44901 45316 45624 46270 46410 46533 47127
47648 48543 48759 49101 49571 50097 50177 50452 51960 52212 52364 52538 52589 52642 53331 54064
54170 54797 55091 56001 56112 56562 56914 57409 57428 57641 58521 58681 58781 58861 59935 60153
60539 61374 62124 62487 62746 63337 63816 63863 136072 233456 235342 246721 259674 260568 261152
261662 262177 262518""".split()))
from functools import lru_cache
@lru_cache(None)
def cost(i):return rank(i)
def choose():
    chosen=[{i for i in base if splits[i]==k} for k in range(2)]
    seen=occupied(base)
    groups=set(map(sr,base))
    for k in range(2):
        other=indices(sorted(chosen[1-k]))
        for b in [0,5,4,3,2,1]:
            need=[11,44,24,9,4,8][b]*(1 if k==0 else 10)-counts(chosen[k])[b]
            if not need:continue
            options=[i for i in C if i in reviewed and i not in splits and i not in excluded and bucket(C[i])==b and sr(i) not in groups]
            for i in sorted(options,key=cost):
                r=C[i]
                if re.search('身臺票|無任瞳|入賣|擔仔幻|屧按|擔仔喚|傱賣|孤行毒飼|醫治獄|發奕|延搶|減事|足鋏完|素百|直煮|贈遭|清熇|紫色的|筷箸|銅像像|頭一過|拍賣贏|內蚵|滾耍|紛傷|送素|痟效|深取|母汪|穩件|任同|陣列管|細膩座|頂為|告束|袂用花氣|結楗|後曲貼|當還|會通帆|ガス|無倚.*號|喙罨工搶',r['target_nan']): continue
                if badparts.intersection(r['original_pair_ids']) or sr(i) in groups or chunks(r)&seen or conflict(r,testrefs) or conflict(r,other) or fragmatch(r,other) or fragmatch(r,testrefs):continue
                if k==0 and any(fragmatch(C[j],indices([i])) for j in chosen[1]):continue
                chosen[k].add(i);groups.add(sr(i));seen.update(chunks(r));need-=1
                if not need:break
            if need:print('missing',k,b,need)
    return chosen
dev,pool=choose()
added=sorted((dev|pool)-set(orig))
def score(rows):
    p=r=0
    for n in range(1,7):
        a=b=c=0
        for row in rows:
            f=lambda t:Counter(t[i:i+n] for i in range(len(t)-n+1))
            x,y=map(f,xy(row));a+=x.total();b+=y.total();c+=(x&y).total()
        p+=c/a/6;r+=c/b/6
    return round(500*p*r/(4*p+r),2)
def stats(ids):
    rows=[C[i] for i in ids];L=[r['source_length'] for r in rows]
    return dict(length_counts=counts(ids),mean=st.mean(L),median=st.median(L),copy_chrF=score(rows),mean_ratio=round(st.mean(map(sim,rows)),2),multi=sum(i>=100000 for i in ids),high=sum(sim(r)>=90 for r in rows))
assert len(dev)==100 and len(pool)==1000 and len(dev|pool)==1100
assert counts(dev)==[11,44,24,9,4,8] and counts(pool)==[10*n for n in counts(dev)]
assert len(set(map(sr,dev|pool)))==1100
assert len(set(parts(dev|pool)))==len(parts(dev|pool))
assert not set(parts(added))&set(parts(orig))
for i in dev|pool:
    r=C[i]
    ids=r['original_pair_ids']
    assert ids==list(range(ids[0],ids[-1]+1))
    assert xy(r)==tuple(''.join(f[j] for j in ids) for f in [zh,nan])
assert not occupied(dev).difference(blocked)&occupied(pool)
report={}
for name,A,B in [('dev_pool',dev,pool),('dev_test',dev,None),('pool_test',pool,None)]:
    right=indices(B) if B else testrefs
    assert not any(chunks(C[i])&blocked or fragmatch(C[i],right) for i in A)
    if B: assert not any(fragmatch(C[i],indices(A)) for i in B)
    report[name]=[]
    for a,b in zip(indices(A),right):
        assert len(set(a))==len(a) and all(x not in y and y not in x for x in a for y in b)
        peak=float(process.cdist(a,b,scorer=fuzz.partial_ratio,workers=4).max())
        assert peak<80
        report[name].append(peak)
print(report)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def emit(name,records):
    with (O/(name+'.jsonl')).open('x',encoding='utf8') as f:
        for r in records:
            print(json.dumps(r,ensure_ascii=False),file=f)

def ordered(ids):
    items=sorted(ids)
    random.Random(43).shuffle(items)
    return [C[i] for i in items]

def audit():
    with (O/'review.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','origin','final_split','decision','reason','source_zh','target_nan',
                                                        'changes','ratio','group_id','original_pair_ids','sentence_count'])
        for i in orig+added+sorted(excluded):
            r=C[i]
            final='development' if i in dev else 'example_pool' if i in pool else ''
            status='exclude' if i in reject or i in excluded else 'rebalance' if i in balance else 'keep'
            reason=reject.get(i) or excluded.get(i) or ('字面相似度達90，調整抽樣' if i in balance else '差異處未見明顯語意衝突')
            changes=' | '.join((a or '∅')+'→'+(b or '∅') for a,b in diff(r))
            w.writerow([i,('development','example_pool')[splits[i]] if i in splits else 'candidate',
                                                            final,status,reason,*xy(r),changes,round(sim(r),2),sr(i),
                                                            json.dumps(r['original_pair_ids']),i//100000+1])

summary=dict(v2_dev=stats(orig[:100]),v2_pool=stats(orig[100:]),dev=stats(dev),pool=stats(pool),
                                                    rejected=len(reject),rebalanced=len(balance),replaced=len(added),
                                                    candidate_exclusions=len(excluded),max_partial_ratio_zh_nan=report,
                                                    normalization='NFC, no whitespace/punctuation, 台→臺 for leakage; chrF 1-6 beta=2 on compact text.',
                                                    method='LLM review of aligned differences with selective full-context checks. Not expert gold labels.',
                                                    selection='Retain accepted V2 except ratio >=90 in 21-100 chars. Rank reviewed replacements by distance to ratio 66 and unfamiliar edits. No test target fitting.',
                                                    limitations='V2 candidate prefilters remain. Byline groups approximate articles. Sentence count may differ. V2 used test length statistics.',
                                                    paragraph='ID = first pair ID + 100000 * (sentence count - 1). Contiguous same-group sentences only.',
                                                    inputs={str(p.relative_to(D)):digest(p) for p in [V/'review.csv',V/'candidates.jsonl',D/'splits/test.jsonl']},
                                                    script=digest(Path(__file__)))
print(summary)
if sys.argv[1:]==['--write']:
    O.mkdir(exist_ok=False)
    d=ordered(dev)
    emit('development',d)
    emit('example_pool',ordered(pool))
    for name,k in [('inputs','source_zh'),('references','target_nan')]:
        emit('development_'+name,[{'id':r['id'],k:r[k]} for r in d])
    audit()
    summary['sha256']={p.name:digest(p) for p in sorted(O.iterdir())}
    with (O/'manifest.json').open('x',encoding='utf8') as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)
