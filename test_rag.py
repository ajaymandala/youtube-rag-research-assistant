import unittest
from rag import *
from pathlib import Path

class Tests(unittest.TestCase):
    def setUp(self):
        p=Path(__file__).resolve().parent
        self.index=Index([c for f in p.glob("sample_*.txt") for c in chunk_segments(parse_captions(f.read_text()),f.stem,max_chars=420,overlap=1)])
    def test_video_id(self):
        self.assertEqual(video_id("https://youtu.be/abcdefghijk"),"abcdefghijk")
        self.assertEqual(video_id("https://www.youtube.com/watch?v=abcdefghijk&t=12"),"abcdefghijk")
        with self.assertRaises(ValueError): video_id("https://example.com/watch?v=abcdefghijk")
    def test_srt(self):
        s=parse_captions("1\n00:00:01,500 --> 00:00:03,000\nHello world.\n\n2\n00:00:04,000 --> 00:00:05,000\nSecond caption.")
        self.assertEqual(s[0].seconds,1.5)
        self.assertEqual(len(s),2)
    def test_vtt(self):
        self.assertEqual(parse_captions("WEBVTT\n\n00:01.500 --> 00:03.000\n<b>Hello</b>\n")[0],Segment(1.5,"Hello"))
    def test_bad_captions(self):
        with self.assertRaises(ValueError): parse_captions("bad input")
    def test_retrieval(self):
        hits=self.index.search("What is supplier OTIF?")
        self.assertIn("Supplier OTIF",hits[0][0].text)
        self.assertIn("[S1]",extract_answer("What is supplier OTIF?",hits))
    def test_unrelated(self):
        self.assertEqual(self.index.search("astronomy nebula telescope"),[])
        self.assertIn("could not find",extract_answer("astronomy",[]))
    def test_empty(self):
        self.assertEqual(Index([]).search("inventory"),[])
    def test_overlap_progress(self):
        segments=[Segment(i,str(i)*120) for i in range(6)]
        chunks=chunk_segments(segments,"Test",max_chars=200,overlap=2)
        self.assertEqual(len(chunks),6)
        self.assertEqual(chunks[-1].start,5)
    def test_timestamp(self):
        c=Chunk("abcdefghijk","Test",70,80,"Example")
        self.assertEqual(c.url,"https://www.youtube.com/watch?v=abcdefghijk&t=70")
        self.assertIsNone(Chunk("","Test",0,0,"Example").url)

if __name__=="__main__":unittest.main()
