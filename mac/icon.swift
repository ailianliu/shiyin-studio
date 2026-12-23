import AppKit
import Foundation
let path = CommandLine.arguments[1]
let folder = URL(fileURLWithPath: CommandLine.arguments[2],isDirectory:true)
try FileManager.default.createDirectory(at:folder, withIntermediateDirectories:true)
guard let img = NSImage(contentsOfFile:path) else {fatalError("SVG unavailable")}
for base in [16,32,128,256,512] {
    for scale in [1,2] {
        let w=base*scale
        let target=NSBitmapImageRep(bitmapDataPlanes:nil,pixelsWide:w,pixelsHigh:w,bitsPerSample:8,samplesPerPixel:4,hasAlpha:true,isPlanar:false,colorSpaceName:.deviceRGB,bytesPerRow:0,bitsPerPixel:0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current=NSGraphicsContext(bitmapImageRep:target)
        NSGraphicsContext.current?.imageInterpolation = .high
        let inset = round(Double(w)*0.09)
        let box=NSRect(x:inset, y:inset,width:Double(w)-2*inset,height:Double(w)-2*inset)
        let shadow=NSShadow()
        shadow.shadowColor=NSColor.black.withAlphaComponent(0.26)
        shadow.shadowBlurRadius=Double(w)*0.028
        shadow.shadowOffset=NSSize(width:0,height:-Double(w)*0.015)
        shadow.set()
        img.draw(in:box,from:.zero,operation:.sourceOver,fraction:1)
        NSGraphicsContext.restoreGraphicsState()
        let url=folder.appendingPathComponent("icon_\(base)x\(base)"+(scale==2 ? "@2x" : "")+".png")
        try target.representation(using:.png,properties:[:])!.write(to:url)
    }
}
