"""Unfamiliar design reading. Synthetic inputs do not need catalogue access."""
import json
import numpy as np
from rhoffline.read.assemblies import framed_repeats
from rhoffline.read.neighbourhoods import neighbourhoods
from rhoffline.read.fans import fans
from rhoffline.read.evidence import coverage
from rhoffline.render import construction_image
from rhoffline.source import Source


def test_split_curve_recovers_fourth_neighbourhood_and_excludes_extras():
    t = np.linspace(0, 4.1, 16)
    unit = np.vstack([r*np.c_[np.cos(t), np.sin(t)] for r in [15, 11]])
    unit[2, 0] += .8
    points = np.vstack([unit, unit[:, ::-1]+60, -unit+120, unit+[180,0], [[180,20]]])
    courses = [dict(indices=list(range(i, i+16)), closed=False) for i in (0,32,64)]
    h, = neighbourhoods(points, courses, 4)
    assert len(h['instances']) == 4
    ids = [i for cp in h['instances'] for i in cp['stations']]
    assert sorted(ids) == list(range(128))
    assert not neighbourhoods(points, courses[:2], 4)
    assert not neighbourhoods(points, courses, 4, blocked=[2])


def test_frame_requires_exact_enclosure_and_rigid_correspondence():
    t = np.arange(16) * np.pi/8
    frame = 10*np.c_[np.cos(t),np.sin(t)]
    inside = np.array([[0,0],[4,0],[0,4],[-4,0],[0,-4]])
    p = np.vstack([frame, frame+50, inside, inside+50, [[80,80]]])
    classes = [dict(id='border', stations=list(range(32)), copies=[],
                    courses=[dict(indices=list(range(j,j+16)), closed=False) for j in (0,16)]),
               dict(id='fill', stations=list(range(32,37)), courses=[],
                    copies=[dict(stations=list(range(37,42)),matrix=[[1,0,50],[0,1,50]])]),
               dict(id='extra', stations=[42], courses=[], copies=[])]
    groups = framed_repeats(p, classes, 4)
    assert len(groups) == 1
    reading = dict(classes=classes, assemblies=groups, ownership=[None]*43)
    assert coverage(reading)['unclassified'] == [42]
    im = construction_image(Source('test', p, 3.1), json.loads(json.dumps(reading)))
    assert im.width >= 510
    p[-1] = [52,52]
    assert not framed_repeats(p, classes, 4)
    p[-1] = [80,80]
    p[20,0] += .6
    assert not framed_repeats(p, classes, 4)


def test_fan_keeps_interleaved_paths_and_empty_intervals():
    def ray(angle, radii):
        return np.outer(radii,[np.cos(angle),np.sin(angle)])
    rows = [ray(theta, np.arange(40,125,4)) for theta in np.arange(5)*.17]
    sparse = [ray(theta,np.arange(55,126,7)) for theta in [.085,.425]]
    p = np.vstack(rows+sparse)
    classes = [dict(stations=list(range(len(p))), copies=[], courses=[
        dict(indices=list(range(i,i+len(rows[0]))),closed=False)
        for i in range(0,5*len(rows[0]),len(rows[0]))])]
    h, = fans(p,classes,4)
    assert list(map(len,h['between'])) == [11,0,11,0]
    assert not fans(p,classes,4,reserved=[0])
    for k in range(5):
        p[np.array(classes[0]['courses'][k]['indices'])] = rows[0]+[0,8*k]
    assert not fans(p,classes,4)

def test_partial_repeat_preserves_short_paths_and_excludes_isolated_pair():
    from rhoffline.read.fields import fields
    rng = np.random.default_rng(141)
    base = rng.uniform(0,40,(18,2))
    points = np.vstack([base+[60*i,0] for i in range(3)] +
                       [[[0,60],[4,60],[8,60],[12,60],[60,60],[64,60],[68,60],[72,60],
                         [0,120],[60,120]]])
    group, = fields(points,list(range(len(points))),4)
    assert sorted(map(len,group['paths'])) == [2]*4+[3]*18
    assert not fields(points[:36],list(range(36)),4)
    assert not fields(np.c_[np.arange(80)*4,np.zeros(80)],list(range(80)),4)


def test_arc_infill_retains_variations():
    from rhoffline.read.interleaved import interleaved
    from rhoffline.read.repeats import _rot
    angles = np.arange(6)*.5
    centres = 120*np.c_[np.cos(angles),np.sin(angles)]
    motif = dict(kind='concentric_motif', instances=[dict(centre_mm=c.tolist()) for c in centres],
                 arc=dict(centre_mm=[0,0],radius_mm=120,instance_order=list(range(6))))
    classes = [dict(id='ornaments',construction_hypotheses=[motif])]
    core = np.array([[90+x*4,y*4] for x in range(5) for y in range(4)])
    p = np.vstack([core@_rot(t+.25).T for t in angles[:-1]])
    p = np.delete(p,0,axis=0)
    h, = interleaved(p,classes,set(range(len(p))),4)
    assert [len(cp['stations']) for cp in h['instances']] == [19]*5
    assert sum(len(cp['unmatched']) for cp in h['instances']) == 4
    assert not interleaved(p,classes,set(range(19,len(p))),4)


def test_exposed_edge_requires_distinct_sides():
    from rhoffline.read.boundaries import continuous_courses
    t = np.linspace(0,np.pi/2,25)
    v = np.c_[np.cos(t),np.sin(t)]
    p = np.vstack([60*v,64*v,56*v])
    classes = [dict(courses=[dict(indices=list(range(25)),closed=False)],stations=list(range(25)),copies=[])]
    h, = continuous_courses(p,classes,set(range(50)),4)
    assert h['kind']=='curved_edge'
    assert not continuous_courses(p,classes,set(range(75)),4)

def test_partial_mirror_reports_missing_partner_and_preserves_order():
    from rhoffline.read.repeats import partial_mirrors, mirrored_courses
    rng = np.random.default_rng(166)
    left = rng.uniform([-100,-25],[-10,25],(35,2))
    p = np.vstack([left, left[:-1]*[-1,1]])
    mirror, = partial_mirrors(p,4)
    assert mirror['unmatched']==[34]
    courses=[dict(indices=list(range(7)),closed=False),
             dict(indices=list(range(41,34,-1)),closed=False)]
    pair, = mirrored_courses(courses, mirror)
    assert pair['reversed']
    courses[1]['indices'][1:3]=courses[1]['indices'][1:3][::-1]
    assert not mirrored_courses(courses,mirror)


def test_ring_of_components_and_missing_copy():
    from rhoffline.read.accents import radial_groups
    from rhoffline.read.repeats import _rot
    component = np.array([[50,0],[54,0],[58,0],[50,4],[54,4]])
    p = np.vstack([component@_rot(angle) for angle in np.arange(8)*np.pi/4])
    h, = radial_groups(p,range(len(p)),4)
    assert len(h['instances'])==8
    assert not radial_groups(p,range(5,len(p)),4)


def test_sparse_lattice_preserves_missing_sites_and_omits_stray():
    from rhoffline.read.accents import sparse_lattice
    from rhoffline.read.repeats import _rot
    z = np.array([(i,j) for i in range(7) for j in range(5) if (i,j)!=(2,3)])
    q = np.vstack([z@_rot(.318)*13 + 51,[301,101]])
    h = sparse_lattice(q,range(len(q)),4)
    assert h['stations']==list(range(len(z)))
    np.testing.assert_allclose(np.array(h['sites'])@h['basis_mm']+h['origin_mm'],q[:-1])
    assert not sparse_lattice(np.c_[np.arange(50)*10, np.zeros(50)], range(50), 4)


def test_no_invented_period_in_long_straight_rows():
    from rhoffline.read.fields import fields
    p = np.array([(i*4,j*4) for i in range(40) for j in range(3)])
    assert not fields(p,range(len(p)),4)


def test_fan_ends_do_not_claim_a_broken_loop_or_double_count_join():
    from rhoffline.read.repeats import _rot
    from rhoffline.read.evidence import layers
    shaft = np.c_[np.arange(36, 85, 4), np.zeros(13)]
    t = np.arange(1,6)*np.pi/3
    end = np.c_[88-4*np.cos(t),4*np.sin(t)]
    points, courses = [], []
    for k in range(5):
        courses.append(dict(indices=list(range(len(points),len(points)+13)),closed=False))
        points.extend(np.vstack((shaft,end if k!=2 else end[1:])) @ _rot(-.18*k))
    p = np.array(points)
    classes = [dict(stations=list(range(len(p))),copies=[],courses=courses)]
    fan, = fans(p, classes, 4)
    terminals, = fan['terminal_groups']
    assert len(terminals)==4
    assert fan['unconfirmed_terminal_rows']==[2]
    for member in terminals:
        assert member['stations'][0]==fan['rows'][member['row']][-1]
    reading = dict(assemblies=[fan],classes=classes,ownership=[None]*len(p))
    groups = layers(reading)
    assert not groups['fan'].intersection(groups['terminal'])
    assert len(groups['terminal'])==20
    assert len(coverage(reading)['unclassified'])==4


def test_paired_border_orders_rosettes_and_counts_shared_rows_once():
    from rhoffline.read.bands import paired_bands
    pts, courses = [], []
    for y in [0,4,20,24,40,44]:
        course = list(range(len(pts), len(pts)+20))
        pts.extend([[4*i, y] for i in range(20)])
        courses.append(dict(indices=course,closed=False))
    angles = np.arange(6)*np.pi/3
    for y in [12,32]:
        for x in [8,20,32,44,56,68]:
            pts.append([x,y])
            pts.extend([x,y]+4*np.c_[np.cos(angles),np.sin(angles)])
    p = np.array(pts)
    classes = [dict(courses=courses,stations=list(range(len(p))),copies=[])]
    groups = paired_bands(p, classes, set(range(len(p))),4)
    assert len(groups)==2
    assert all(len(g['rosettes'])==6 for g in groups)
    reading = dict(classes=classes,assemblies=groups,ownership=[None]*len(p))
    assert coverage(reading)['covered']==len(p)
    assert not coverage(reading)['overlapping_layers']
    # A missing middle rosette breaks the regular order in one band.
    groups = paired_bands(p,classes,set(range(len(p)))-set(range(134,141)),4)
    assert len(groups)==1


def test_mirrored_cluster_requires_complete_partner_and_noncollinear_shape():
    from rhoffline.read.accents import mirrored_clusters
    a = np.array([[10,0],[14,0],[12,3.45],[25,0],[29,0],[33,0]],float)
    p = np.vstack([a,a*[-1,1]])
    classes = [dict(id='P0',stations=list(range(12)),construction_hypotheses=[
        dict(kind='partial_mirror',normal=[1,0],intercept_mm=0)])]
    h, = mirrored_clusters(p,classes,set(range(12)),4)
    assert len(h['master'])==3
    assert not mirrored_clusters(p,classes,set(range(12))-{6},4)


def test_detached_trim_requires_proximity_and_same_step():
    from rhoffline.read.assemblies import linked_trims
    units = [[0,1],[2,3],[4,5]]
    classes = [dict(id='P0',copies=[],stations=list(range(6)),construction_hypotheses=[
        dict(kind='translated_strip',step_mm=[20,0],units=units)])]
    p = np.array([[0,0],[4,0],[20,0],[24,0],[40,0],[44,0],[0,10],[20,10],[40,10]],float)
    field = dict(kind='translated_field',step_mm=[-20,0],paths=[[8,7,6]])
    linked_trims(p,classes,[field],4)
    assert field.pop('linked_strip')['companions']==[[6],[7],[8]]
    p[-3:,1] += 50
    linked_trims(p,classes,[field],4)
    assert 'linked_strip' not in field


def test_staggered_layout_preserves_narrow_centre_and_rejects_unaligned_row():
    from rhoffline.read.layout import staggered
    from rhoffline.read.repeats import _rot
    centres=np.array([[0,0],[10,8],[20,0],[30,8],[38,0],[50,8],[58,0]],float)
    layout=staggered(centres@_rot(.87),2)
    assert sorted(len(row['instance_order']) for row in layout['rows'])==[3,4]
    assert np.isclose(min(min(row['intervals_mm']) for row in layout['rows']),18)
    centres[2,1]+=4
    assert not staggered(centres,2)

def test_rectangular_lattice_requires_every_site_once():
    from rhoffline.read.cells import rectangular_lattice
    from rhoffline.read.repeats import _rot
    coords = np.array([(x,y) for x in range(9) for y in range(6)])
    basis = _rot(.57)*4
    p = coords@basis+[5,7]
    hint = [dict(construction='lattice',fold=4,basis=basis.tolist(),origin=[5,7])]
    assert rectangular_lattice(p,hint,4)['shape']==[9,6]
    p[1] = p[2]
    assert rectangular_lattice(p,hint,4) is None


def test_detached_array_needs_whole_copy_and_actual_neighbours():
    from rhoffline.read.layout import piece_array, coordinated_trims
    group = np.array([[0,0],[4,0],[8,0],[4,4],[4,-4]])
    p = np.vstack([group+[i*20,y] for y in [0,17] for i in range(4)]).astype(float)
    classes = []
    for k in [0,20]:
        cl=dict(id=str(k),stations=list(range(k,k+5)),copies=[
            dict(stations=list(range(k+i,k+i+5))) for i in [15,5,10]])
        h=piece_array(p,cl,4)
        assert h['instance_order']==[0,2,3,1]
        cl['construction_hypotheses']=[h]
        classes.append(cl)
    relation, = coordinated_trims(p,classes,4)
    assert relation['nearest_intervals_mm']==[9]*4
    p[20:,1]+=40
    assert not coordinated_trims(p,classes,4)
    p[9,0]+=1
    assert not piece_array(p,classes[0],4)


def test_repeated_stars_refuse_to_hide_a_missing_internal_stone():
    from scipy.spatial import cKDTree
    from shapely import Polygon, contains_xy
    from rhoffline.read.repeats import _rot
    from rhoffline.read.stars import repeated_stars
    a = np.arange(10)*np.pi/5
    outline = np.c_[np.cos(a), np.sin(a)]*np.tile([32,17],5)[:,None]
    tips = outline[::2]
    grid = np.array([[4*i,4*j] for i in range(-10,11) for j in range(-10,11)],float)
    inside = grid[contains_xy(Polygon(outline),*grid.T)]
    x = np.vstack([inside[cKDTree(tips).query(inside)[0]>3], tips])
    x += np.random.default_rng(14).normal(0,.02,x.shape)
    p = np.vstack([x@_rot(t*.28)+[100*t,0] for t in range(4)])
    group, = repeated_stars(p,4)
    assert len(group['instances'])==4
    assert all(len(cp['tips'])==5 and len(cp['stations'])==len(x) for cp in group['instances'])
    broken = np.delete(p,np.linalg.norm(x,axis=1).argmin(),axis=0)
    for g in repeated_stars(broken,4):
        assert all(cp['centre_mm'][0]>50 for cp in g['instances'])
    assert not repeated_stars(grid,4)


def test_curved_order_preserves_empty_end_gaps():
    from rhoffline.read.layout import curved_order, ornament_gaps
    t=np.arange(7)*.27
    centres=210*np.c_[np.cos(t),np.sin(t)]
    path=curved_order(centres)
    assert path
    a=np.arange(8)*np.pi/4
    ornament=np.vstack([5*np.c_[np.cos(a),np.sin(a)],[0,0]])
    p=np.vstack([ornament+mid for mid in ((centres[:-1]+centres[1:])/2)[1:-1]])
    classes=[dict(id='P1',stations=list(range(9)),
                  copies=[dict(stations=list(range(i,i+9))) for i in [9,18,27]])]
    group,=ornament_gaps(p,classes,centres,path['instance_order'],4)
    assert group['instances_in_gaps'][0] is None and group['instances_in_gaps'][-1] is None
    assert len(group['frames'])==4
    assert not curved_order(np.vstack([centres, centres[1]+[1,0]]))
