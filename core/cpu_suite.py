"""No GPU, tokenizer assets or model required. Never generates or executes a real function."""
from pathlib import Path
import runpy
from bpe import BPE
from function_test import main as functions
from protocol_test import check
from session_test import test
from waypoint_test import main as waypoints
class ByteFixture(BPE):
    def __init__(self):
        self.terms=[bytes((i,)) for i in range(256)]
    def encode(self,text):
        return list(text.encode('utf8'))
    def chat(self,messages):
        # Keep the deliberately small simulated test context bounded.
        if not all(m['role'] in ('user','assistant','system','developer') for m in messages):raise ValueError('role')
        return self.encode(''.join(m['content'] for m in messages))
def main():
    codec=ByteFixture()
    check(codec);functions(codec);test();waypoints()
    for name in ['metrics_test.py','lexical_test.py','echo_test.py']:
        runpy.run_path(name,run_name='__main__')
    print('No model was loaded. HTTP checks used synthetic bytes on private loopback ports.')
if __name__=='__main__':main()