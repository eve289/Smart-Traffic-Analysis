import sys, json, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import count_evaluation as ev


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.meta = self.folder/"run_metadata.json"
        self.events = self.folder/"crossing_events.csv"
        self.info = dict(input_name="test.mp4", processed_frames=50, crossing_count=2,
            config=dict(left_x_range=[.24,.53],right_x_range=[.57,.87],line_y_ratio=.75))
        self.meta.write_text(json.dumps(self.info),encoding="utf-8")
        self.header = "track_id,frame,direction,class_name\n"
        self.events.write_text(self.header+"1,3,向下,car\n2,10,向上,truck\n",encoding="utf-8-sig")
        self.run = ev.load_run(self.folder)
        self.manual = {"向下":2,"向上":0}

    def test_directions_can_cancel(self):
        rows = ev.compare(self.run,self.manual)
        self.assertEqual([r["差值"] for r in rows],[0,-1,1])
        self.assertIsNone(rows[2]["相对误差 (%)"])

    def test_optional_types(self):
        m = dict(self.manual,汽车=2,卡车=0,公交车=0,摩托车=0)
        self.assertEqual(ev.compare(self.run,m)[4]["差值"],1)
        with self.assertRaises(ValueError):
            ev.compare(self.run,dict(m,汽车=1))

    def test_invalid_labels(self):
        for m in ({},{"正向":1,"反向":2},dict(self.manual,向下=-1),dict(self.manual,向上=1.5)):
            with self.assertRaises(ValueError):
                ev.compare(self.run,m)

    def test_saving_and_change_detection(self):
        original = self.events.read_bytes()
        ev.save(self.run,self.manual)
        self.assertEqual(ev.read_saved(self.run),self.manual)
        self.assertEqual(self.events.read_bytes(),original)
        self.meta.write_text(json.dumps(dict(self.info,model="other")),encoding="utf-8")
        with self.assertRaises(ValueError):
            ev.read_saved(ev.load_run(self.folder))

    def test_custom_roi_zero_events(self):
        self.info.update(crossing_count=0,config=dict(line_mode="custom",
            custom_lines=[[[.36,.43],[.4,.59]]],roi_enabled=True,
            roi_x_range=[.15,.75],roi_y_range=[.3,.96]))
        self.meta.write_text(json.dumps(self.info),encoding="utf-8")
        self.events.write_text(self.header,encoding="utf-8")
        run=ev.load_run(self.folder)
        self.assertIn("ROI",run["details"]["区域"])
        self.assertEqual(ev.compare(run,{"正向":1,"反向":0})[0]["相对误差 (%)"],100)

    def test_duplicate_and_count_mismatch(self):
        for tail in ["1,3,向下,car\n","1,3,向下,car\n1,4,向下,car\n"]:
            self.events.write_text(self.header+tail,encoding="utf-8")
            with self.assertRaises(ValueError):
                ev.load_run(self.folder)

    def test_multi_video_mae(self):
        a = ev.summary(self.run,self.manual)
        self.assertIsNone(ev.video_mae([a,a]))
        b = dict(a)
        b.update({"视频":"B.mp4","总数 · 绝对误差":3})
        self.assertEqual(ev.video_mae([a,b]),1.5)

    def test_csv_safe_names(self):
        data=ev.export_csv([{"视频":"=1+2","差值":-2}]).decode("utf-8-sig")
        self.assertIn("'=1+2,-2",data)

    def test_direction_vehicle_matrix(self):
        values = ev.matrix(self.run["directions"], self.run["counts"])
        self.assertEqual(values[0], {"车型":"汽车","向下":1,"向上":0,"合计":1})
        self.assertEqual(values[1]["向上"], 1)
        self.assertEqual(values[-1]["合计"], 2)

    def test_swapped_types_hidden_by_totals(self):
        m = dict.fromkeys(ev.cells(self.run), 0)
        m["向下 · 卡车"] = m["向上 · 汽车"] = 1
        rows = ev.compare(self.run, m)
        self.assertTrue(all(r["差值"] == 0 for r in rows[:7]))
        self.assertEqual(sum(r["绝对误差"] for r in rows[7:]), 4)

    def test_matrix_roundtrip(self):
        m = dict.fromkeys(ev.cells(self.run), 0)
        m["向下 · 汽车"] = 3
        ev.save(self.run, m)
        self.assertEqual(ev.read_saved(self.run), m)
        self.assertEqual(ev.summary(self.run,m)["向下 · 汽车 · 差值"], -2)

    def test_matrix_legacy_export(self):
        import csv, io
        old = ev.summary(self.run, self.manual)
        new = ev.summary(self.run, dict.fromkeys(ev.cells(self.run),0))
        first, second = csv.DictReader(io.StringIO(ev.export_csv([old,new]).decode("utf-8-sig")))
        self.assertEqual(first["向上 · 卡车 · 人工"], "")
        self.assertEqual(first["向上 · 卡车 · 系统"], "1")
        self.assertEqual(second["向上 · 卡车 · 人工"], "0")
        self.assertEqual(second["向上 · 卡车 · 相对误差 (%)"], "")

    def test_incomplete_matrix_cannot_overwrite(self):
        ev.save(self.run, self.manual)
        m = dict.fromkeys(ev.cells(self.run), 0)
        for invalid in (dict(m,汽车=3),dict(list(m.items())[1:]),dict(m,**{"向下 · 卡车":-1})):
            with self.assertRaises(ValueError):
                ev.save(self.run,invalid)
        self.assertEqual(ev.read_saved(self.run),self.manual)

    def test_custom_matrix(self):
        self.info["config"] = dict(line_mode="custom", custom_lines=[[[.36,.43],[.4,.59]]])
        self.meta.write_text(json.dumps(self.info),encoding="utf-8")
        self.events.write_text(self.header+"1,3,正向,truck\n2,10,反向,car\n",encoding="utf-8")
        run = ev.load_run(self.folder)
        m = dict.fromkeys(ev.cells(run),0)
        m["正向 · 汽车"], m["正向 · 卡车"], m["反向 · 汽车"] = 24,1,23
        self.assertEqual([r["人工"] for r in ev.compare(run,m)[:5]],[48,25,23,47,1])
        self.assertEqual(run["counts"]["正向 · 卡车"],1)
