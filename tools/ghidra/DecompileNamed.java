// Decompile a named list of functions to text files.
//
// Usage (headless; the project is opened read-only, nothing is saved back):
//   ghidra-analyzeHeadless <projdir> <projname> -process <program> -readOnly -noanalysis \
//       -scriptPath tools/ghidra -postScript DecompileNamed.java <names.txt> <outdir>
//
// names.txt: one pattern per line, '#' starts a comment.
//   =<symbol>      exact symbol name (mangled or demangled, whatever Ghidra holds)
//   <substring>    every FUNC symbol whose name contains the substring (capped, see MAX_PER_PATTERN)
//   @0x<addr>      the function at that address (image-relative, PIE base 0)
//
// For each match it writes <outdir>/<sanitised-name>@<addr>.c with a header line giving the
// symbol name and address, then the decompiler's C. If the program was imported without
// analysis the function is created on demand at the symbol's address.
//
// @category factorio-bot

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.app.cmd.function.CreateFunctionCmd;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Function;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import ghidra.program.model.symbol.SymbolType;

import java.io.File;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class DecompileNamed extends GhidraScript {
    private static final int MAX_PER_PATTERN = 60;
    private static final int TIMEOUT_S = 180;

    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 2) {
            printerr("usage: DecompileNamed.java <names.txt> <outdir>");
            return;
        }
        List<String> patterns = new ArrayList<>();
        for (String line : Files.readAllLines(new File(args[0]).toPath())) {
            String s = line.strip();
            if (s.isEmpty() || s.startsWith("#")) continue;
            patterns.add(s);
        }
        File outDir = new File(args[1]);
        outDir.mkdirs();

        // Collect targets: address -> name, in pattern order.
        Map<Address, String> targets = new LinkedHashMap<>();
        List<Symbol> all = new ArrayList<>();
        SymbolIterator it = currentProgram.getSymbolTable().getAllSymbols(true);
        while (it.hasNext()) {
            Symbol sym = it.next();
            if (sym.getSymbolType() == SymbolType.FUNCTION || sym.getSymbolType() == SymbolType.LABEL) {
                if (sym.getAddress().isMemoryAddress()
                        && currentProgram.getMemory().getBlock(sym.getAddress()) != null
                        && currentProgram.getMemory().getBlock(sym.getAddress()).isExecute()) {
                    all.add(sym);
                }
            }
        }
        println("executable symbols: " + all.size());
        for (String p : patterns) {
            int n = 0;
            if (p.startsWith("@")) {
                Address a = toAddr(Long.decode(p.substring(1)));
                targets.putIfAbsent(a, "addr_" + p.substring(1));
                continue;
            }
            boolean exact = p.startsWith("=");
            String needle = exact ? p.substring(1) : p;
            for (Symbol sym : all) {
                String name = sym.getName(true);
                String raw = sym.getName();
                boolean hit = exact ? (raw.equals(needle) || name.equals(needle))
                                    : (raw.contains(needle) || name.contains(needle));
                if (!hit) continue;
                if (!targets.containsKey(sym.getAddress())) {
                    targets.put(sym.getAddress(), raw);
                    n++;
                }
                if (n >= MAX_PER_PATTERN) {
                    println("pattern capped at " + MAX_PER_PATTERN + ": " + p);
                    break;
                }
            }
            if (n == 0 && !exact) println("no match: " + p);
            if (n == 0 && exact && !targets.containsValue(needle)) println("no match: " + p);
        }

        DecompInterface ifc = new DecompInterface();
        DecompileOptions opts = new DecompileOptions();
        ifc.setOptions(opts);
        ifc.toggleCCode(true);
        ifc.toggleSyntaxTree(true);
        ifc.setSimplificationStyle("decompile");
        if (!ifc.openProgram(currentProgram)) {
            printerr("decompiler failed to open program: " + ifc.getLastMessage());
            return;
        }
        int ok = 0, fail = 0;
        for (Map.Entry<Address, String> e : targets.entrySet()) {
            if (monitor.isCancelled()) break;
            Address a = e.getKey();
            Function f = getFunctionAt(a);
            if (f == null) {
                disassemble(a);
                CreateFunctionCmd cmd = new CreateFunctionCmd(a);
                cmd.applyTo(currentProgram, monitor);
                f = getFunctionAt(a);
            }
            String safe = e.getValue().replaceAll("[^A-Za-z0-9_.]", "_");
            if (safe.length() > 150) safe = safe.substring(0, 150);
            File out = new File(outDir, safe + "@" + a + ".c");
            try (PrintWriter w = new PrintWriter(out, "UTF-8")) {
                w.println("// symbol: " + e.getValue());
                w.println("// address: 0x" + a);
                if (f == null) {
                    w.println("// ERROR: could not create a function here");
                    fail++;
                    continue;
                }
                w.println("// ghidra name: " + f.getName(true) + "  size: " + f.getBody().getNumAddresses());
                DecompileResults r = ifc.decompileFunction(f, TIMEOUT_S, monitor);
                if (r == null || !r.decompileCompleted()) {
                    w.println("// ERROR: " + (r == null ? "null" : r.getErrorMessage()));
                    fail++;
                } else {
                    w.println(r.getDecompiledFunction().getC());
                    ok++;
                }
            }
        }
        ifc.dispose();
        println("decompiled ok=" + ok + " failed=" + fail + " -> " + outDir);
    }
}
