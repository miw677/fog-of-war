import{t as e}from"./jsx-runtime-Cx0BB4qO.js";var t=`<h3 id="starter-guide-fog-of-war-chess-starter-kit">Fog of War Chess starter kit</h3>
<p>Choose a starter from <code>starters/</code>, edit it, and upload that folder as a ZIP.
The kit includes Python, C++, Rust and CPU neural examples, plus a referee for
local testing. Submit your bot's folder, not the entire kit.</p>
<h4 id="starter-guide-quick-start">Quick start</h4>
<ol>
<li>Copy one folder from <code>starters/python</code>, <code>starters/cpp</code>, <code>starters/rust</code>, or
<code>starters/neural</code>. The Python default, <code>uniform_random.py</code>, samples uniformly
among all legal moves, including castling, en passant and all four promotion
choices.</li>
<li>Edit the bot. Keep <code>run.sh</code> in the ZIP root. C++, Rust and neural examples
include <code>build.sh</code>; the basic Python bot runs directly. The server invokes
these with Bash, so you do not need to mark the scripts executable. Upload
source, scripts and model weights together.</li>
<li>ZIP the contents of that folder. A single enclosing folder is also accepted.
Leave out your virtual environment, <code>.git</code> and compiler caches. Symlinks are
not accepted. The server runs every submission in the course runtime
described below.</li>
<li>Open your instructor-provided team link to connect and sign in, then upload
the ZIP on the Submit page. You can also enter your course-issued team token
after connecting manually. Keep the link and token private; never put them
in source code or the ZIP. Reopen your team link after reloading the page.</li>
<li>Automatic activation is checked by default: once the build and tests pass, the
version joins the arena even if you have left the page. Uncheck it before
uploading if you prefer to activate manually. Use <strong>Cancel build/test</strong> to
stop a queued or running build or test. Open <strong>Build &amp; test logs</strong> to follow
progress.</li>
<li>To switch bots later, choose <strong>Activate version</strong> on any version that passed
validation. Already assigned matches finish with their original versions.</li>
</ol>
<p>The upload limit is <strong>128 MiB compressed, 512 MiB expanded, and 10,000 entries</strong>.
The compiled bundle has the same limits. There is a 30-second interval between
uploads and a limit of two pending builds per team. Team storage and version
quotas also apply.</p>
<h4 id="starter-guide-versions-and-elo">Versions and Elo</h4>
<p>Your team starts at 1500 Elo. Every rated game updates that same rating with
K=8, across all versions. Switching versions does not reset your rating or remove
past results. The reference team, <code>baseline.py</code>, stays at 1000.</p>
<p>The Leaderboard ranks teams by Elo. Its win/draw/loss counts cover your active
version; the rating includes all versions. Matchmaking chooses the first team
uniformly at random, then favors opponents with similar Elo. Each pair plays
both colors.</p>
<p>Matches run until the competition deadline. Games assigned before the deadline
finish and count.</p>
<h4 id="starter-guide-test-your-own-code-locally">Test your own code locally</h4>
<p>Open a terminal in this extracted kit, then run:</p>
<pre tabindex="0" aria-label="Code example"><code class="language-sh">python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python referee.py --trusted-local \\
  --white '.venv/bin/python uniform_random.py --seed 1' \\
  --black '.venv/bin/python uniform_random.py --seed 2' \\
  --white-name 'Uniform 1' --black-name 'Uniform 2' \\
  --base-time 180 --increment 2 --max-plies 1000 --output example-match.json
</code></pre>
<p>The referee saves the game data to <code>example-match.json</code> for analysis. Replace either
bot command with your own executable. The local runner executes programs on
your machine without a sandbox: use it only for code you trust. The course
server runs submissions in isolated sandboxes.</p>
<p>Compile the C++ or Rust starter by running <code>bash build.sh</code> inside its language
folder. The resulting <code>bot</code> executable can be supplied to the local referee.
The server compiles your source for Linux amd64; do not upload a Mac executable.</p>
<h4 id="starter-guide-stdin-stdout-protocol">Stdin / stdout protocol</h4>
<p>Each bot is one persistent process. It first receives:</p>
<pre tabindex="0" aria-label="Code example"><code class="language-text">fow
w 180 2
</code></pre>
<p>The second line gives your color (<code>w</code> or <code>b</code>), base time in seconds and increment
in seconds. After reading both lines, initialize your bot, write <code>ready</code> followed
by a newline, and flush <code>stdout</code> within <strong>15 seconds</strong>. For example, in Python:</p>
<pre tabindex="0" aria-label="Code example"><code class="language-python">print("ready", flush=True)
</code></pre>
<p>Initialization is outside the game clock. Both the local referee and the arena
require this response. The referee sends no observations until both bots are
ready; a missing or late response loses the game.</p>
<p>Before <strong>every ply</strong> (one player's move), both players receive a 64-character
observation in a1, b1, …, h8 order. Uppercase pieces are White, lowercase pieces
are Black, <code>-</code> is a visible empty square, and <code>?</code> is unseen. For example, White
initially sees:</p>
<pre tabindex="0" aria-label="Code example"><code class="language-text">RNBQKBNRPPPPPPPP----------------????????????????????????????????
</code></pre>
<p>Only the moving player then receives its remaining time as a numeric line.
Reply with <code>move</code>, a space, and a move in UCI notation, such as:</p>
<pre tabindex="0" aria-label="Code example"><code class="language-text">move e2e4
</code></pre>
<p>End the line with a newline and flush <code>stdout</code>. For promotion, append <code>q</code>, <code>r</code>,
<code>b</code> or <code>n</code> to the move; for example, <code>move e7e8q</code> promotes to a queen.
Never send a move before receiving a clock prompt, including during the
opponent's turn. Any other <code>stdout</code> line, including a blank line or repeated
<code>ready</code>, forfeits the game and stops the bot;
use <code>stderr</code> for diagnostics. <code>stdout</code> is limited to 4 KiB per line, 1 MiB per game
and 256 queued lines. Illegal moves, expired clocks, malformed responses,
premature exit and excessive <code>stdout</code> lose the game. Excessive <code>stderr</code> produces
a warning; see <a href="#starter-guide-debug-output-and-private-logs">Debug output and private logs</a>.</p>
<p>During play, your bot receives only its observations and clock prompts. It
receives no final king-capture prompt or final observation when the game ends.
Afterward, the downloadable replay includes the full board and both players'
observations.</p>
<p>Games use <strong>180 seconds + 2 seconds per move</strong>. Your bot's entire process,
including child processes and threads, is paused after <code>ready</code> and after each
move. It resumes on its next turn, with memory preserved and any queued
observations waiting on <code>stdin</code>. It cannot compute during the opponent's turn.
Time spent paused, or pausing and resuming, is not charged to the game clock.</p>
<h4 id="starter-guide-rules-used-by-the-referee">Rules used by the referee</h4>
<p><code>referee.py</code> uses the same board rules as the arena. See the
<a href="https://www.mit.edu/~6.7980/fow/?tab=rules">Rules tab</a> for the full explanation
and examples of unusual situations. The main differences from ordinary chess are:</p>
<ul>
<li>There is no check or checkmate restriction. A move that leaves the moving
player's king capturable loses immediately. Merely threatening the opponent's
king gives that opponent its normal next turn to escape.</li>
<li>Castling may start, cross or finish on attacked squares. The king and rook
must have their castling rights, with no pieces between them. Castling into
attack is legal but loses after the move.</li>
<li>Movement, captures, promotion and en passant otherwise follow ordinary chess.</li>
<li>You see your pieces and the destinations of all moves allowed by these rules,
even moves that would expose your king. An opposing piece blocking a pawn's
forward move stays hidden; a pawn capturable en passant
is visible even when the capture would be pinned in orthodox chess.</li>
<li>Threefold repetition or 100 plies without a capture or pawn move draw
automatically. There is no insufficient-material draw. Having no legal moves
means a loss.</li>
<li>Games that reach 1,000 plies end as rated draws.</li>
</ul>
<p>The Python starter uses only its own observations and remembered castling rights.
It infers en passant from consecutive observations. With no <code>--seed</code>, it uses
operating-system entropy; supply a seed for repeatable development games.
The separate <code>baseline.py</code> prefers captures and omits en passant inference.
The smaller C++ and Rust examples omit both castling and en passant inference.
They are starting points for your own strategy.</p>
<h4 id="starter-guide-runtime-and-resource-limits">Runtime and resource limits</h4>
<p>The course runtime provides the following software. No GPUs are available.</p>
<table>
<thead>
<tr>
<th>Software</th>
<th>Version</th>
<th>Notes</th>
</tr>
</thead>
<tbody><tr>
<td>Python</td>
<td>3.14.8</td>
<td>Standard CPython</td>
</tr>
<tr>
<td>NumPy</td>
<td>2.3.5</td>
<td></td>
</tr>
<tr>
<td>python-chess</td>
<td>1.999</td>
<td>Includes chess 1.11.2</td>
</tr>
<tr>
<td>PyTorch</td>
<td>2.10.0+cpu</td>
<td>CPU only</td>
</tr>
<tr>
<td>JAX</td>
<td>0.11.2</td>
<td>CPU only</td>
</tr>
<tr>
<td>jaxlib</td>
<td>0.11.2</td>
<td>CPU only</td>
</tr>
<tr>
<td>ONNX Runtime</td>
<td>1.24.2</td>
<td>Python package and native C/C++ CPU SDK</td>
</tr>
<tr>
<td>ONNX</td>
<td>1.20.1</td>
<td></td>
</tr>
<tr>
<td>C++ compiler (<code>g++</code>)</td>
<td>12.2.0</td>
<td>C++20 supported</td>
</tr>
<tr>
<td>Rust compiler (<code>rustc</code>)</td>
<td>1.85.1</td>
<td>Starters use the 2021 edition</td>
</tr>
</tbody></table>
<p>The native ONNX Runtime C/C++ SDK is at <code>/opt/onnxruntime</code>; see
the C++ guide at <code>starters/cpp/README.md</code> inside the starter ZIP for the include,
linker and runtime-library flags.
Existing versions keep their original runtime; submit a new version to use an
added runtime dependency.</p>
<p>JAX runs on CPU. Import libraries and compile any JIT functions you need before
printing <code>ready</code>; this initialization must fit within the 15-second allowance.
Each game starts a fresh process, so an in-memory JIT cache does not carry over
from the build or another game.</p>
<p>Python dependency installation and Cargo/network downloads are unavailable in
student builds and games. Include additional dependencies inside your ZIP
and build Rust packages with <code>cargo build --release --offline</code> when using Cargo.</p>
<p>Builds and games run in a gVisor sandbox with these limits:</p>
<table>
<thead>
<tr>
<th>Resource</th>
<th>Limit</th>
</tr>
</thead>
<tbody><tr>
<td>CPU</td>
<td>2 physical cores / 4 hardware threads</td>
</tr>
<tr>
<td>Memory</td>
<td>4 GiB per bot</td>
</tr>
<tr>
<td>Processes</td>
<td>64</td>
</tr>
<tr>
<td>Writable workspace</td>
<td>768 MiB, stored in RAM</td>
</tr>
<tr>
<td><code>/tmp</code></td>
<td>128 MiB, stored in RAM</td>
</tr>
<tr>
<td>Build time</td>
<td>5 minutes</td>
</tr>
<tr>
<td>Bot initialization</td>
<td>15 seconds, before the game clock starts</td>
</tr>
<tr>
<td>Network</td>
<td>Unavailable</td>
</tr>
</tbody></table>
<p>The runtime filesystem is read-only except for the workspace and <code>/tmp</code>.
Both writable areas count toward the memory limit, along with model weights
and working memory. No changes to memory or files survive into the next game.
Sandbox setup has a separate 10-second limit before your bot receives its
protocol headers.</p>
<p>Both bots in a game share the same cores. Your opponent is paused on your turn;
other matches use separate cores. The runtime defaults OpenMP, OpenBLAS and MKL
to one thread. To use more, configure the library's thread count explicitly.
Benchmark one, two and four threads: four hardware threads still share two
physical cores.</p>
<h4 id="starter-guide-validation">Validation</h4>
<p>Validation runs a full game against the baseline in both colors under the same
180+2 time control and resource limits. Winning, drawing or losing normally all
pass validation. A timeout or confirmed out-of-memory kill during play produces
a warning, and testing continues in the other color. Other crashes,
initialization failures, illegal moves and malformed protocol output fail
validation. The runtime must confirm an OOM kill; exit code 137 or a printed
OOM message alone is not enough.</p>
<p>Validation games do not count toward Elo. Timeouts and OOM in rated games are
losses.</p>
<h4 id="starter-guide-neural-starter">Neural starter</h4>
<p><code>starters/neural</code> demonstrates a feedforward policy, a recurrent policy and
one-ply value search. Train on your own computer and submit the source and
weights. If you do not supply trained weights, the build generates untrained
weights so you can test loading and inference.</p>
<p>The build exports PyTorch weights to ONNX for fast startup within the
15-second initialization limit. Its <code>build.sh</code> preserves a supplied <code>policy.pt</code>.
The starter uses two intra-op threads and one inter-op thread for inference.
Load the model once and keep it, along with any recurrent state, for the game.
Use evaluation mode with gradients disabled. The preinstalled libraries do not
count toward ZIP limits.</p>
<h4 id="starter-guide-debug-output-and-private-logs">Debug output and private logs</h4>
<p>Write debug logs to <code>stderr</code>. The arena saves only the last 16 KiB per bot.
A <code>stderr</code> line over 4 KiB or more than 1 MiB total produces a warning in
validation and game reports, without causing a forfeit.
Printing still consumes your bot's CPU and clock budget. <code>stdout</code> protocol limits
remain enforced.</p>
<p>For a completed game, open the <strong>Games</strong> tab, choose <strong>Log</strong> in its row, then
<strong>Private stderr</strong>, and enter your team token. You can read or download your
bot's log. The token stays in memory only and is cleared when the dialog closes.
Server details are redacted; logs flagged as possibly containing secrets are
withheld for staff review. Missing or expired logs are shown as unavailable.</p>
`,n=e();function r(){return(0,n.jsx)(`div`,{className:`starter-readme-content`,dangerouslySetInnerHTML:{__html:t}})}export{r as default};