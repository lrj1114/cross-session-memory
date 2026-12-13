import copy
import unittest
import numpy as np
from park_memory.replay_odometry import derive_motion_display,rigid_alignment,trajectory_discontinuities


def fixture(count=10):
    theta=.4;r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
    frames=[];timeline={}
    for i in range(count):
        pose=np.eye(4);pose[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]];pose[:3,3]=[i*.1,(i*.1)**2,0]
        good=i<5 or i>=9
        loc=dict(status='localized' if good else 'unlocalized',reason='geometry' if good else 'expired',last_visual_verification_at=100.)
        f=dict(frame_id=i,timestamp=100+i*.1,odometry=dict(status='tracked',epoch=0,local_T_camera=pose.tolist(),travelled_distance_m=i*.15),localization=loc)
        world=r@pose[:3,3]+[4,5,6]
        timeline[i]=dict(frame_id=i,timestamp=f['timestamp'],camera_position=world.tolist() if good else None,
            camera=dict(forward=[np.cos(theta),np.sin(theta)],hfov_deg=90.) if good else None)
        frames.append(f)
    return frames,timeline


class ReplayMotionTests(unittest.TestCase):
    def test_route_diagnostics_distinguish_corrections_from_tracking_loss(self):
        rows = [dict(frame_id=i, time=i*.1, position=p, estimated=estimated) for i,(p,estimated) in enumerate([
            (None,False), ([0,0,0],False), ([.1,0,0],True), ([12,0,0],False),
            (None,False), ([12.2,0,0],True), (None,False), ([12.4,0,0],False),
            ([12.5,0,0],False), ([12.6,0,0],False)])]
        before=copy.deepcopy(rows);events=trajectory_discontinuities(rows)
        self.assertEqual(rows,before)
        self.assertEqual([e['kind'] for e in events], ['map_correction','tracking_gap'])
        self.assertAlmostEqual(events[0]['distance_m'],11.9)
        self.assertEqual(events[1]['missing_frames'],2)
        self.assertEqual(events[1]['before_position'],[12,0,0])
        self.assertEqual(events[1]['after_position'],[12.4,0,0])
        self.assertFalse(any(e['connection_drawn'] for e in events))
        self.assertTrue(all(e['first_frame']>0 for e in events))

    def test_current_motion_uses_only_past_anchors_without_changing_acceptance(self):
        frames,timeline=fixture();before=copy.deepcopy((frames,timeline))
        estimates,summary=derive_motion_display(frames,timeline)
        prefix,_=derive_motion_display(frames[:7],{i:r for i,r in timeline.items() if i<7})
        self.assertEqual(estimates[6],prefix[6]);self.assertIsNone(timeline[6]['camera_position'])
        self.assertEqual(before,(frames,timeline));self.assertFalse(estimates[6]['verified'])
        self.assertFalse(estimates[6]['future_frames_used']);self.assertEqual(estimates[6]['reference_frame_id'],4)
        self.assertEqual(summary['estimated_frames'],4)
        np.testing.assert_allclose(estimates[6]['forward'],[np.cos(.4),np.sin(.4)],atol=1e-8)
        np.testing.assert_allclose(estimates[6]['position'],
            [4+.6*np.cos(.4)-.36*np.sin(.4),5+.6*np.sin(.4)+.36*np.cos(.4),6],atol=1e-8)
        # A future conflicting map pose cannot retroactively move past estimates.
        timeline[9]['camera_position']=[99,99,99]
        changed,_=derive_motion_display(frames,timeline)
        self.assertEqual(changed[6],estimates[6])

    def test_invalid_tracking_epoch_or_expired_bound_produces_no_current_estimate(self):
        frames,timeline=fixture()
        frames[6]['odometry']['status']='lost';frames[7]['odometry']['epoch']=1
        estimates,_=derive_motion_display(frames,timeline)
        self.assertIn(5,estimates);self.assertNotIn(6,estimates);self.assertNotIn(7,estimates);self.assertNotIn(8,estimates)
        estimates,_=derive_motion_display(*fixture(),max_age_s=.45)
        self.assertEqual(estimates,{})

    def test_unconstrained_or_inconsistent_alignment_is_rejected(self):
        a=np.array([[0,0,0],[1,0,0],[2,0,0]])
        self.assertIsNone(rigid_alignment(a,a))
        a=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]])
        b=a.copy();b[-1]+=[10,0,0]
        self.assertIsNone(rigid_alignment(a,b))

    def test_missing_or_future_visual_anchor_cannot_create_an_estimate(self):
        for value in [None,1000.,float('nan')]:
            frames,timeline=fixture()
            for f in frames:f['localization']['last_visual_verification_at']=value
            estimates,_=derive_motion_display(frames,timeline)
            self.assertEqual(estimates,{})

    def test_backward_sensor_time_and_implausible_local_jump_are_rejected(self):
        frames,timeline=fixture();timeline[6]['timestamp']=99.
        with self.assertRaises(ValueError):derive_motion_display(frames,timeline)
        frames,timeline=fixture();frames[6]['odometry']['local_T_camera'][0][3]+=50
        estimates,_=derive_motion_display(frames,timeline)
        self.assertNotIn(6,estimates)

if __name__=='__main__':unittest.main()
