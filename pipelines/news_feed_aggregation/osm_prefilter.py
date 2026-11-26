"""Local OSM candidate index and conservative hints for Google requests."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
from .cities import CITIES
from .place_quality import normalized

VERSION = 'osm_prefilter_v1'


def name_key(value):
    value = normalized(value)
    value = re.sub(r'^(?:calle|avenida|av\.?|calzada|calz\.?)\s+', '', value)
    return ' '.join(re.findall(r'[^\W_]+', value))


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def build(pbf, out, city):
    import osmium
    from shapely.geometry import shape, box
    from shapely.errors import GEOSException
    if out.exists():
        raise ValueError('OSM index exists; choose a new --out')
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary=out.with_suffix(out.suffix+'.building')
    if temporary.exists():
        raise ValueError('Unfinished index exists; choose another output')
    conn=sqlite3.connect(temporary)
    conn.executescript('CREATE TABLE metadata (payload TEXT); CREATE TABLE features (id TEXT PRIMARY KEY, name TEXT, kind TEXT, geometry TEXT, nodes TEXT, tags TEXT); CREATE TABLE names (key TEXT, id TEXT); CREATE INDEX names_key ON names(key);')
    bounds=CITIES[city]['bbox'];clip=box(*bounds);factory=osmium.geom.GeoJSONFactory()
    counts={};errors=0
    def add(identifier,tags,kind,geometry,nodes=()):
        if not geometry.intersects(clip):return
        conn.execute('INSERT OR IGNORE INTO features VALUES (?,?,?,?,?,?)',(identifier,tags['name'],kind,json.dumps(geometry.__geo_interface__),json.dumps(nodes),json.dumps(tags)))
        names=[tags.get(k,'') for k in ('name','alt_name','official_name','short_name','name:es','name:sr','name:sr-Latn')]
        for key in sorted({name_key(n) for text in names for n in text.split(';') if n.strip()}):
            conn.execute('INSERT INTO names VALUES (?,?)',(key,identifier))
        counts[kind]=counts.get(kind,0)+1
        if sum(counts.values()) % 10000 == 0:
            print('Indexed features:',counts,flush=True)
    class Handler(osmium.SimpleHandler):
        def node(self,n):
            if not n.location.valid() or not (bounds[0]<=n.location.lon<=bounds[2] and bounds[1]<=n.location.lat<=bounds[3]):return
            tags=dict(n.tags)
            if not tags.get('name') or not any(k in tags for k in ('amenity','shop','tourism','leisure','place')):return
            from shapely.geometry import Point
            if n.location.valid():add('n'+str(n.id),tags,'poi',Point(n.location.lon,n.location.lat))
        def way(self,w):
            nonlocal errors
            tags=dict(w.tags)
            if not tags.get('name') or not tags.get('highway'):return
            try:
                positions=[(n.lon,n.lat) for n in w.nodes]
                if not positions:return
                xs,ys=zip(*positions)
                if max(xs)<bounds[0] or min(xs)>bounds[2] or max(ys)<bounds[1] or min(ys)>bounds[3]:return
                geometry=shape(json.loads(factory.create_linestring(w)))
                add('w'+str(w.id),tags,'street',geometry,[(n.ref,n.lon,n.lat) for n in w.nodes])
            except (RuntimeError,ValueError,GEOSException):errors+=1
        def area(self,a):
            nonlocal errors
            tags=dict(a.tags)
            if not tags.get('name'):return
            admin=tags.get('boundary')=='administrative'
            if not admin and not any(k in tags for k in ('amenity','shop','tourism','leisure','place')):return
            try:add('a'+str(a.id),tags,'admin' if admin else 'poi',shape(json.loads(factory.create_multipolygon(a))))
            except (RuntimeError,ValueError,GEOSException):errors+=1
    try:
        print('Building local OSM names, road nodes and area index…',flush=True)
        Handler().apply_file(str(pbf),locations=True,idx='flex_mem',filters=[osmium.filter.KeyFilter('name')])
        meta=dict(version=VERSION,city=city,bbox=bounds,pbf_path=str(pbf.resolve()),pbf_sha256=digest(pbf),counts=counts,geometry_errors=errors)
        conn.execute('INSERT INTO metadata VALUES (?)',(json.dumps(meta),));conn.commit()
    finally:conn.close()
    temporary.rename(out)
    print('OSM index:',out.resolve(),counts,flush=True)
    return out


def distance(a,b):
    lon,lat=map(math.radians,a);x,y=map(math.radians,b)
    v=math.sin((lat-y)/2)**2+math.cos(lat)*math.cos(y)*math.sin((lon-x)/2)**2
    return 6371000*2*math.asin(min(1,math.sqrt(v)))


class OSMIndex:
    def __init__(self,path,city):
        self.path=path.resolve();self.sha256=digest(path)
        self.signature=(self.path.stat().st_mtime_ns,self.path.stat().st_size,self.path.stat().st_ino)
        conn=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True)
        self.meta=json.loads(conn.execute('SELECT payload FROM metadata').fetchone()[0]);conn.close()
        if self.meta.get('version')!=VERSION or self.meta.get('city')!=city or self.meta.get('bbox')!=CITIES[city]['bbox']:
            raise ValueError('OSM index city/version/bounds mismatch')
    def find(self,name):
        signature=(self.path.stat().st_mtime_ns,self.path.stat().st_size,self.path.stat().st_ino)
        if signature != self.signature:
            raise ValueError('Pinned OSM index changed during processing')
        conn=sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True)
        try:
            # More than 100 candidates is unresolved, not a licence to choose first.
            rows=conn.execute('SELECT DISTINCT f.* FROM features f JOIN names n ON n.id=f.id WHERE n.key=? LIMIT 101',(name_key(name),)).fetchall()
        finally:conn.close()
        return [dict(id=r[0],name=r[1],kind=r[2],geometry=json.loads(r[3]),nodes=json.loads(r[4]),tags=json.loads(r[5])) for r in rows]
    def hint(self,plan,entity=None):
        from shapely.geometry import shape,Point
        entity=entity or {};kind=plan['kind'];district=entity.get('district')
        result=dict(version=VERSION,status='unresolved',source_index_sha256=self.sha256,candidates=[],applied=False)
        if kind=='address':
            result['reason']='address_requires_building_match';return result
        if kind=='intersection':
            pieces=re.split(r'\s+(?:y|&)\s+',plan['name'],maxsplit=1,flags=re.I)
            if len(pieces)!=2:return result
            left=[f for f in self.find(pieces[0]) if f['kind']=='street'];right=[f for f in self.find(pieces[1]) if f['kind']=='street']
            candidates=left+right
        else:
            candidates=self.find(plan['name']);left=right=[]
            if kind=='street':candidates=[f for f in candidates if f['kind']=='street']
            elif kind in {'district','neighbourhood','city'}:candidates=[f for f in candidates if f['kind']=='admin' or f['tags'].get('place')]
            else:candidates=[f for f in candidates if f['kind']=='poi']
            if kind=='park':candidates=[f for f in candidates if f['tags'].get('leisure') in {'park','nature_reserve'}]
        result['candidates']=[dict(id=f['id'],name=f['name'],kind=f['kind']) for f in candidates]
        if len(candidates)>100:result['reason']='too_many_candidates';return result
        polygons=[]
        if district:
            polygons=[shape(f['geometry']) for f in self.find(district) if f['kind']=='admin' and f['tags'].get('boundary')=='administrative']
            if len(polygons)!=1:
                result['reason']='district_boundary_unresolved';return result
            def inside(f):return polygons[0].covers(shape(f['geometry']))
            candidates=[f for f in candidates if inside(f)]
            if kind=='intersection':
                left=[f for f in left if inside(f)];right=[f for f in right if inside(f)]
        if kind=='intersection':
            nodes={n[0]:[n[1],n[2]] for f in left for n in f['nodes']}
            points={tuple(nodes[n[0]]) for f in right for n in f['nodes'] if n[0] in nodes}
            if len(points)!=1:
                result['reason']='intersection_not_unique';return result
            point=list(points.pop());bbox=[point[0]-.003,point[1]-.003,point[0]+.003,point[1]+.003]
            query=plan['query']
        elif kind=='street' and candidates:
            # One connected road component only; same name alone is insufficient.
            remaining=list(candidates);connected=[remaining.pop(0)];ids={n[0] for n in connected[0]['nodes']}
            while remaining:
                linked=[f for f in remaining if ids & {n[0] for n in f['nodes']}]
                if not linked:break
                for f in linked:remaining.remove(f);connected.append(f);ids.update(n[0] for n in f['nodes'])
            if remaining:result['reason']='disconnected_roads';return result
            from shapely.ops import unary_union
            geometry=unary_union([shape(f['geometry']) for f in connected]);bbox=list(geometry.bounds);point=list(geometry.representative_point().coords[0]);query=connected[0]['name']
        elif len(candidates)==1:
            feature=candidates[0];geometry=shape(feature['geometry']);bbox=list(geometry.bounds);point=list(geometry.representative_point().coords[0]);query=feature['name']
        else:result['reason']='name_not_unique';return result
        if max(bbox[2]-bbox[0],bbox[3]-bbox[1])>.25:
            result['reason']='extent_too_broad';return result
        west,south,east,north=self.meta['bbox']
        if not (west<=point[0]<=east and south<=point[1]<=north):
            result['reason']='candidate_outside_city_bounds';return result
        context=list(dict.fromkeys([v.strip() for v in plan['query'].split(',')[1:] if v.strip()]+[v for v in [district,entity.get('city'),entity.get('state')] if v]))
        result.update(status='unique_candidate',applied=True,query=', '.join([query]+context),
            center=point,bbox=[max(west,bbox[0]-.002),max(south,bbox[1]-.002),min(east,bbox[2]+.002),min(north,bbox[3]+.002)],
            kind=kind,reason='osm_candidate_bias_only')
        return result


@lru_cache(maxsize=4)
def load_index(path,city):return OSMIndex(Path(path),city)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pbf',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--city',choices=CITIES,default='mexico_city');a=p.parse_args();build(a.pbf,a.out,a.city)


if __name__=='__main__':main()
