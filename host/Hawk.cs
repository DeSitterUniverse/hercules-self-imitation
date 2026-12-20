using System;
using System.IO;
using System.IO.Compression;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using BizHawk.Common;
using BizHawk.Client.Common;
using BizHawk.Emulation.Common;
using BizHawk.Emulation.Cores;
using BizHawk.Emulation.Cores.Sony.PSX;
using BizHawk.Emulation.Cores.Waterbox;
using BizHawk.Emulation.DiscSystem;

// BizHawk 2.11.1, Nymashock, default pad. No frontend, audio device, Lua or UI clock.
sealed class Hawk : ICoreFileProvider, IDiscAsset
{
    [DllImport("kernel32", CharSet=CharSet.Unicode)]
    static extern bool SetDllDirectory(string path);
    [DllImport("kernel32")]
    static extern bool SetStdHandle(int id, IntPtr handle);
    [DllImport("kernel32")]
    static extern IntPtr GetStdHandle(int id);
    readonly byte[] bios;
    public Hawk(string firmware) { bios = File.ReadAllBytes(firmware); }
    public string GetRetroSaveRAMDirectory(string s) { throw new NotSupportedException(); }
    public string GetRetroSystemPath(string s) { throw new NotSupportedException(); }
    public string GetUserPath(string s, bool b) { throw new NotSupportedException(); }
    public byte[] GetFirmware(FirmwareID id, string msg)
    {
        return id.System == "PSX" && id.Firmware == "U" ? bios : null;
    }
    public byte[] GetFirmwareOrThrow(FirmwareID id, string msg)
    {
        var data = GetFirmware(id, msg);
        if (data == null) throw new InvalidDataException("Unconfigured BIOS " + id);
        return data;
    }
    public ValueTuple<byte[], GameInfo> GetFirmwareWithGameInfoOrThrow(FirmwareID id, string msg)
    {
        return ValueTuple.Create(GetFirmwareOrThrow(id, msg), new GameInfo());
    }

    public Disc DiscData {get; set;}
    public DiscType DiscType {get {return DiscType.SonyPSX;}}
    public string DiscName {get; set;}

    static int Main(string[] args)
    {
        try {
            if (!SetDllDirectory(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "dll")))
                throw new IOException("Cannot load BizHawk DLLs");
            // Waterbox writes diagnostics to native stdout. Keep a private copy
            // of the original pipe exclusively for the binary response stream.
            Console.SetOut(Console.Error);
            using (var output = new BinaryWriter(Console.OpenStandardOutput())) {
                if (!SetStdHandle(-11, GetStdHandle(-12))) throw new IOException("Redirect failed");
                Run(args, output);
            }
            return 0;
        } catch (Exception e) {
            Console.Error.WriteLine(e);
            return 1;
        }
    }
    static void Run(string[] args, BinaryWriter output)
    {
        Database.InitializeDatabase(args[3], null, true);
        var files = new Hawk(args[1]) { DiscName = Path.GetFileNameWithoutExtension(args[0]) };
        var parameters = new CoreLoadParameters<NymaCore.NymaSettings,NymaCore.NymaSyncSettings> {
            Game = new GameInfo { System = "PSX", Name = files.DiscName },
            Comm = new CoreComm(Console.Error.WriteLine, (s,f) => Console.Error.WriteLine(s),
                                  files, CoreComm.CorePreferencesFlags.None, null),
            Settings = new NymaCore.NymaSettings(), SyncSettings = new NymaCore.NymaSyncSettings(),
            Roms = new List<IRomAsset>(), Discs = new List<IDiscAsset>{files},
            DeterministicEmulationRequested = true
        };
        using (var disc = files.DiscData = Disc.LoadAutomagic(args[0]))
        using (var core = new Nymashock(parameters))
        using (var input = new BinaryReader(Console.OpenStandardInput())) {
            bool forwardOnly = args[2] == "--forward-only";
            if (args[2] != "-" && !forwardOnly)
            using (var zip = ZipFile.OpenRead(args[2]))
            using (var packed = zip.GetEntry("Core.bin.zst").Open())
            using (var data = new MemoryStream()) {
                packed.CopyTo(data);
                data.Position = 0;
                using (var state = Zstd.DecompressZstdStream(data)) {
                    state.Position = 0;
                    core.LoadStateBinary(new BinaryReader(state));
                }
            }
            Serve(core, input, output, forwardOnly);
        }
    }

    static readonly string[] Buttons = { "D-Pad Right", "D-Pad Left", "X", "\u25a1",
        "\u25cb", "D-Pad Up", "D-Pad Down", "Start", "R1", "L1", "\u25b3" };

    static void Serve(Nymashock core, BinaryReader input, BinaryWriter output, bool forwardOnly)
    {
        var pad = new SimpleController(core.ControllerDefinition);
        var ram = core.ServiceProvider.GetService<IMemoryDomains>()["MainRAM"];
        // The .NET Framework compiler predates BizHawk's unmanaged type constraint.
        var range = typeof(BizHawk.Common.RangeExtensions).GetMethod("RangeToExclusive",
            new Type[] {typeof(long), typeof(long)});
        var bulk = typeof(MemoryDomain).GetMethod("BulkPeekByte");
        var states = new Dictionary<int,MemoryStream>();
        byte[] video = null;
        foreach (var label in Buttons) {
            if (!pad.Definition.BoolButtons.Contains("P1 " + label))
                throw new InvalidDataException(label + ": " + String.Join(",",pad.Definition.BoolButtons));
        }
        output.Write(forwardOnly ? 0x34465248 : 0x34435248);  // HRF4 or HRC4
        output.Write(core.Frame);
        output.Flush();
        while (true) {
            int op = input.BaseStream.ReadByte();
            if (op < 1) break;
            if (forwardOnly && op != 3 && op != 4)
                throw new InvalidOperationException("Snapshots disabled during evaluation");
            int key = input.ReadByte();
            if (op == 1) {
                if (!states.ContainsKey(key)) states[key] = new MemoryStream();
                var buffer = states[key];
                buffer.SetLength(0);
                core.SaveStateBinary(new BinaryWriter(buffer));
                output.Write((int)buffer.Length);
            } else if (op == 2) {
                var buffer = states[key];
                buffer.Position = 0;
                core.LoadStateBinary(new BinaryReader(buffer));
                output.Write(core.Frame);
            } else if (op == 3) {
                int count = input.ReadByte();
                // Keep command durations exact, but never hide a death inside
                // a long option that happens to end after a respawn.
                bool died = false;
                for (int p=0; p<count; p++) {
                    int mask = input.ReadUInt16(), frames = input.ReadUInt16();
                    for (int b=0; b<Buttons.Length; b++)
                        pad["P1 " + Buttons[b]] = (mask & (1 << b)) != 0;
                    for (int i=0; i<frames; i++) {
                        core.FrameAdvance(pad, key != 0 && p == count-1 && i == frames-1, false);
                        died |= ram.PeekByte(0x34F34) == 0;
                    }
                }
                output.Write(core.Frame);
                output.Write(ram.PeekUint(0x72A80,false));
                output.Write(died ? (byte)0 : ram.PeekByte(0x34F34));
                output.Write(ram.PeekUint(0x73A78,false));
                output.Write(ram.PeekUint(0x1D8F58,false));
                output.Write(ram.PeekUint(0x1D97C4,false));
                output.Write(ram.PeekByte(0x100FD8));
                if (key != 0) {
                    int w = core.BufferWidth, h = core.BufferHeight;
                    output.Write(w);
                    output.Write(h);
                    int len = w*h*4;
                    if (video == null || video.Length < len) video = new byte[len];
                    Buffer.BlockCopy(core.GetVideoBuffer(),0,video,0,len);
                    output.Write(video,0,len);
                }
            } else if (op == 4) {
                int offset = input.ReadInt32(), length = input.ReadInt32();
                if (offset < 0 || length <= 0 || offset + (long)length > ram.Size)
                    throw new InvalidDataException("Invalid read range");
                var data = new byte[length];
                var window = range.Invoke(null,new object[] {(long)offset, offset+(long)length});
                bulk.Invoke(ram,new object[] {window, data});
                output.Write(data);
            } else if (op == 5) {
                var saved = states[key];
                output.Write((int)saved.Length);
                saved.WriteTo(output.BaseStream);
            } else if (op == 6) {
                int length = input.ReadInt32();
                if (length < 1 || length > (64 << 20)) throw new InvalidDataException();
                using (var saved = new MemoryStream(input.ReadBytes(length)))
                    core.LoadStateBinary(new BinaryReader(saved));
                output.Write(core.Frame);
            } else throw new InvalidDataException("Bad operation");
            output.Flush();
        }
    }
}
