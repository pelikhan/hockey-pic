use framework "Foundation"
use scripting additions

set sourceFolder to choose folder with prompt "Choose the same card or folder you opened in Hockey Pic Studio."
set picks to filesForFolder(POSIX path of sourceFolder)
set pickCount to count of picks
if pickCount is 0 then error "No photos selected."
display dialog "Import " & pickCount & " selected photos into Apple Photos? For local copies, first enable Copy items to the Photos library in Photos > Settings > General." buttons {"Cancel", "Import"} default button "Import" cancel button "Cancel"
with timeout of 3600 seconds
    tell application id "com.apple.Photos"
        activate
        set importedItems to import picks without skip check duplicates
    end tell
end timeout
display dialog "Photos imported " & (count of importedItems) & " of " & pickCount & " selected photos. Check Photos for duplicates and iCloud sync status." buttons {"OK"} default button "OK"

on filesForFolder(folderPath)
    set fm to current application's NSFileManager's defaultManager()
    set root to (current application's NSString's stringWithString:folderPath)'s stringByResolvingSymlinksInPath()
    set picks to {}
    repeat with entry in selectedFiles()
        set {encodedPath, expectedSize, expectedTime} to contents of entry
        set relativePath to (current application's NSString's stringWithString:encodedPath)'s stringByRemovingPercentEncoding()
        set fullPath to root's stringByAppendingPathComponent:relativePath
        if not (fullPath's isEqualToString:(fullPath's stringByResolvingSymlinksInPath())) then
            error "Invalid path or symbolic link: " & relativePath
        end if
        set attrs to fm's attributesOfItemAtPath:fullPath |error|:(missing value)
        if attrs is missing value or (attrs's fileType() as text) is not "NSFileTypeRegular" then
            error "Cannot find the original. Check the selected folder: " & relativePath
        end if
        set modifiedTime to (attrs's fileModificationDate()'s timeIntervalSince1970() as real) * 1000
        if (attrs's fileSize() as real) is not expectedSize or modifiedTime < expectedTime - 2 or modifiedTime > expectedTime + 2 then
            error "File changed. Download a fresh selection from Hockey Pic Studio: " & relativePath
        end if
        set end of picks to (POSIX file (fullPath as text)) as alias
    end repeat
    return picks
end filesForFolder

on selectedFiles()
    return {(* SELECTED_FILES *)}
end selectedFiles
