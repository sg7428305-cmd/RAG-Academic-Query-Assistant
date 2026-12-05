import unittest

from src.security_utils import (
    MAX_UPLOAD_BYTES,
    is_within_directory,
    safe_filename,
    validate_upload,
)


class SecurityUtilityTests(unittest.TestCase):
    def test_safe_filename_removes_path_components(self):
        self.assertEqual(safe_filename("../../notes.pdf"), "notes.pdf")

    def test_safe_filename_rejects_empty(self):
        with self.assertRaises(ValueError):
            safe_filename("...")

    def test_valid_upload(self):
        self.assertEqual(validate_upload("lecture.PDF", 1024), "lecture.PDF")

    def test_rejects_unsupported_extension(self):
        with self.assertRaises(ValueError):
            validate_upload("program.exe", 100)

    def test_rejects_empty_file(self):
        with self.assertRaises(ValueError):
            validate_upload("notes.txt", 0)

    def test_rejects_file_over_limit(self):
        with self.assertRaises(ValueError):
            validate_upload("large.pdf", MAX_UPLOAD_BYTES + 1)

    def test_path_containment(self):
        self.assertTrue(is_within_directory("/tmp/work/a.txt", "/tmp/work"))
        self.assertFalse(is_within_directory("/tmp/other/a.txt", "/tmp/work"))


if __name__ == "__main__":
    unittest.main()
