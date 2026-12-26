from track import *
import sys
sc,modes=sys.argv[1].split(','),[int(x) for x in sys.argv[2].split(',')]
L=go(sc,modes);json.dump(L,open(f'g/track_{sys.argv[3]}.json','w'))
for mo in modes:
 for m in('old','new'):summ([v for v in L if v[0]['m']==m and v[0]['mode']==mo],f'{sys.argv[3]} mode{mo} {m}')
