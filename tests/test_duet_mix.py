"""CPU-only checks of the kept singer's routing, using synthetic signals."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from audition import render_pair
from mixing import _gain, mix


RATE = 44100


class DuetMixTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.lead = self.root/'dry.wav'
        self.music = self.root/'music.wav'
        self.partner = self.root/'partner.wav'
        self.output = self.root/'mix.wav'

    def test_preserves_partner_through_overlap_effects_and_block_boundary(self):
        t = np.arange(6*RATE+1820)/RATE
        sf.write(self.lead, .17*np.sin(2*np.pi*980*t), RATE, subtype='FLOAT')
        sf.write(self.music, .12*np.sin(2*np.pi*930*t), RATE, subtype='FLOAT')
        kept = np.column_stack((.15*np.sin(2*np.pi*432*t), .06*np.sin(2*np.pi*577*t)))
        kept[:RATE//2] = 0
        kept[-400:] = 0
        sf.write(self.partner, kept[:-400], RATE, subtype='FLOAT')
        original = self.partner.read_bytes()
        solo = self.root/'solo.wav'
        controls = dict(vocal_db=-12, music_db=-9, reverb=66, delay_ms=79, focus=95,
                        beauty='bright', beauty_amount=70, beauty_output=solo)
        mix(self.lead, self.music, self.output, **controls)
        base = sf.read(self.output)[0]
        lead_only = solo.read_bytes()
        mix(self.lead, self.music, self.output, partner=self.partner, **controls)
        added = sf.read(self.output)[0]-base
        # Unchanged stereo, original timing, independent level. No limiter
        # action is needed on these signals, so subtraction isolates her stem.
        np.testing.assert_allclose(added, kept*_gain([kept], -18, 0), atol=4e-7)
        self.assertEqual(self.partner.read_bytes(), original)
        self.assertEqual(solo.read_bytes(), lead_only)
        with self.assertRaises(ValueError):
            mix(self.lead, self.music, self.partner, partner=self.partner)
        with self.assertRaises(ValueError):
            mix(self.lead, self.music, self.output, partner=self.partner,
                beauty='warm', beauty_output=self.partner)

    def test_faint_residue_not_boosted(self):
        zeros = np.zeros(RATE)
        sf.write(self.lead, zeros, RATE)
        sf.write(self.music, zeros, RATE)
        faint = np.column_stack((zeros, .002*np.sin(2*np.pi*315*np.arange(RATE)/RATE)))
        sf.write(self.partner, faint, RATE, subtype='FLOAT')
        mix(self.lead, self.music, self.output, partner=self.partner, reverb=0)
        np.testing.assert_allclose(sf.read(self.output)[0], faint, atol=1.3e-7)

    def test_paired_preview_uses_male_reference_and_keeps_partner_only_in_mix(self):
        t = np.arange(18*40000)/40000
        sf.write(self.lead, .13*np.sin(2*np.pi*225*t), 40000, subtype='FLOAT')
        reference = self.root/'male.wav'
        t = np.arange(18*RATE)/RATE
        sf.write(reference, .16*np.sin(2*np.pi*225*t), RATE)
        sf.write(self.music, np.zeros(len(t)), RATE)
        signal = .12*np.sin(2*np.pi*(390*t+8*t*t))
        signal[t<6] = 0
        sf.write(self.partner, np.column_stack((signal,-signal)), RATE, subtype='FLOAT')
        position = 4.253

        def simulate(*args, **kwargs):
            payload = json.loads(kwargs['input'])
            self.assertEqual(payload['reference'], str(reference))
            self.assertEqual(payload['offset'], 125)
            data, rate = sf.read(payload['source'])
            sf.write(payload['output'], data*.5, rate, subtype='FLOAT')

        with patch('audition.subprocess.run', side_effect=simulate) as refine:
            before, after, start, dry, wet = render_pair(
                self.lead, position, 'off', 0, refine=dict(level=65), origin={},
                reference=reference, partner=self.partner, compare='mix', both=True,
                mix_options=dict(reverb=0, delay_ms=120))
        refine.assert_called_once()
        self.assertEqual(start, position)
        offset = round(position*RATE)
        for blob in (before, after):
            stereo = sf.read(BytesIO(blob))[0]
            self.assertEqual(stereo.shape, (12*RATE,2))
            side = (stereo[:,0]-stereo[:,1])[500:-500]
            expected = signal[offset+500:offset+12*RATE-500]
            self.assertGreater(np.corrcoef(side, expected)[0,1], .99999)
        for blob in (dry, wet):
            stereo = sf.read(BytesIO(blob))[0]
            np.testing.assert_array_equal(stereo[:,0], stereo[:,1])
        with self.assertRaisesRegex(ValueError, '男声分轨'):
            render_pair(self.lead, position, 'off', 0, refine=dict(level=65), partner=self.partner)
